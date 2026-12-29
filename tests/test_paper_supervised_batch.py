"""
(c) Inria

Tests of the batch of the paper's two supervised runs (arXiv:2606.00080, Table 6: batch size 64).
The presets declare it as ``images_per_step``, and ``planktonzilla.train.check_images_per_step``
refuses a launch whose optimizer step would see another number of images, before the dataset is
prepared and the model built.

No test here has a GPU or starts a second process. The check takes the devices of a process and
the processes of a launch from the two properties of ``TrainingArguments`` that the ``Trainer``
reads (transformers 5.27.1), and the tests set those two:

* ``n_gpu``. ``TrainingArguments.train_batch_size`` is ``per_device_train_batch_size *
  max(1, self.n_gpu)``; ``Trainer.__init__`` takes it as the batch of its data loader
  (``self._train_batch_size = args.train_batch_size``), and ``Trainer._wrap_model`` wraps the
  model in ``torch.nn.DataParallel`` when ``self.args.n_gpu > 1``.
* ``world_size``. ``Trainer.get_total_train_batch_size`` returns ``self._train_batch_size *
  args.gradient_accumulation_steps * dp_world_size``, where ``dp_world_size`` is
  ``args.world_size`` for a model that is not split over its processes.

The fixture ``allocation`` replaces the two properties on the class, so that every
``TrainingArguments`` of the test reports the allocation the test names, the ones
``planktonzilla.train.train`` creates itself included. Everything else of the arguments is real:
they are instantiated from the composed configuration, as ``train`` instantiates them. That the
``Trainer`` multiplies these two properties as the check does is tested with a real ``Trainer``
(``test_the_number_is_the_one_the_trainer_computes``). What no test here can show is that the two
properties hold the right numbers on a real allocation: that is the part of transformers and of
accelerate. It was seen once, by hand, on a CPU: in a ``torchrun`` of two processes with
``training_arguments.use_cpu=true`` they were 0 and 2, and the ``Trainer`` logged a total train
batch size of 64 for a per-device batch of 32.
"""

import itertools
import logging
import random
import re
from types import SimpleNamespace

import hydra
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from transformers import Trainer, TrainingArguments

from planktonzilla import train
from planktonzilla.paper import reference

from .test_experiment_protocol import IRREPARABLE
from .test_paper_supervised_configs import CONFIG_DIR, EXPERIMENTS, REPOSITORY, composed

# An override of the training arguments, as a refusal writes it and as the command line takes it.
OVERRIDE = re.compile(r"training_arguments\.\w+=\d+")
FIXED_AT_64 = (
    "and the configuration fixes it at 64 (images_per_step; the paper's presets declare the batch size of Table 6 there). "
)
UNCHECKED = "images_per_step=null removes the check, and trains another recipe."
# The line `train` logs before it creates the arguments the check reads.
COUNTING = "Counting the images per optimizer step of this launch, which the configuration fixes: images_per_step=64."


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    """`paths.root_dir` is ${oc.env:PROJECT_ROOT}; the two variables that move the data are unset."""
    monkeypatch.setenv("PROJECT_ROOT", str(REPOSITORY))
    monkeypatch.delenv("PZ_PAPER_DATA", raising=False)
    monkeypatch.delenv("PZ_PAPER_ROOT", raising=False)


@pytest.fixture
def allocation(monkeypatch):
    """Make every `TrainingArguments` report the devices of a process and the processes of a launch that a test names.

    `allocation(devices=4, processes=1)` is one process that sees four GPUs, `allocation(devices=1,
    processes=32)` the 32 processes of `scripts/train.sh` with one GPU each (in a distributed launch `n_gpu`
    is 1), `allocation(devices=0, processes=1)` a CPU. The module docstring says why these two properties.
    """

    def simulate(devices: int, processes: int) -> None:
        monkeypatch.setattr(TrainingArguments, "n_gpu", property(lambda self: devices))
        monkeypatch.setattr(TrainingArguments, "world_size", property(lambda self: processes))

    return simulate


@pytest.fixture
def real_trainer():
    """Leave the process as a test found it after it has created a real `Trainer`.

    `Trainer.__init__` seeds the python, numpy and torch generators and fills the state accelerate keeps for
    the whole process. Both are put back, so that no later test depends on having run after this file.
    """
    from accelerate.state import AcceleratorState

    # numpy's global generator, and not a `Generator` of the test's own, because it is the one `set_seed` seeds.
    generators = (random.getstate(), np.random.get_state(), torch.get_rng_state())  # noqa: NPY002
    yield
    random.setstate(generators[0])
    np.random.set_state(generators[1])  # noqa: NPY002
    torch.set_rng_state(generators[2])
    AcceleratorState._reset_state(reset_partial_state=True)


def launch(tmp_path, *overrides: str, experiment: str = "paper_supervised_vit_b16"):
    """The configuration of a launch and its `TrainingArguments`, instantiated as `train` instantiates them."""
    cfg = composed(experiment, f"paths.output_dir={tmp_path}", *overrides)
    return cfg, hydra.utils.instantiate(cfg.training_arguments, _convert_="all")


def lines_of_train(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == "planktonzilla.train"]


# ----------------------------------------------------------------------------------------
# The declaration
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_the_two_presets_declare_the_batch_size_of_table_6(name):
    """An optimizer step of a run of the paper sees the 64 images of Table 6, and the preset says so in a key.

    Read in the file, where the key has to be for the preset to carry it whatever it inherits, and in the
    composed configuration, which is what `train` reads.
    """
    assert OmegaConf.load(CONFIG_DIR / "experiment" / f"{name}.yaml").images_per_step == 64

    cfg = composed(name)

    assert cfg.images_per_step == 64 and type(cfg.images_per_step) is int
    assert cfg.images_per_step == reference.TABLE_6_SUPERVISED["batch_size"]
    # The form the preset is written in gives that number in one process on one device.
    assert cfg.training_arguments.per_device_train_batch_size * cfg.training_arguments.gradient_accumulation_steps == 64


def test_no_other_experiment_fixes_its_images_per_step():
    """The key is the paper's presets' alone, so every other experiment trains as it did, unchecked.

    This one holds before the check existed too: it is here so that it goes on holding.
    """
    others = sorted(path.stem for path in (CONFIG_DIR / "experiment").glob("*.yaml") if path.stem not in EXPERIMENTS)
    assert "default" in others and len(others) >= 9

    for name in others:
        assert "images_per_step" not in OmegaConf.load(CONFIG_DIR / "experiment" / f"{name}.yaml"), name
        if name not in IRREPARABLE:
            assert composed(name).get("images_per_step") is None, name


# ----------------------------------------------------------------------------------------
# The number, and the launches that give it
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", EXPERIMENTS)
@pytest.mark.parametrize("devices", [0, 1], ids=["a CPU", "one GPU"])
def test_a_preset_passes_in_one_process_on_a_cpu_and_on_one_gpu(name, devices, tmp_path, allocation, caplog):
    """The form the presets are written for is accepted, and the log says what was counted.

    Simulated by setting `TrainingArguments.n_gpu` to 0 (a CPU) or 1 (one GPU) and `.world_size` to 1. Both
    are one device: `train_batch_size`, which the `Trainer` takes as the batch of its loader, multiplies the
    per-device batch by `max(1, n_gpu)`, and the `Trainer` uses `DataParallel` above one GPU only.
    """
    allocation(devices=devices, processes=1)
    cfg, arguments = launch(tmp_path, experiment=name)

    with caplog.at_level(logging.INFO, logger="planktonzilla.train"):
        assert train.check_images_per_step(cfg, arguments) == 64

    assert lines_of_train(caplog) == [
        "Images per optimizer step: 64 (per_device_train_batch_size 64 x 1 device(s) per process x 1 process(es) x "
        "gradient_accumulation_steps 1), as the configuration fixes it (images_per_step)."
    ]


@pytest.mark.skipif(torch.cuda.device_count() > 1, reason="for the machines the suite runs on: no GPU, or one")
def test_the_arguments_of_this_machine_pass_as_they_are(tmp_path):
    """Nothing is simulated here: the properties are transformers' own, in the one process of the test."""
    cfg, arguments = launch(tmp_path)

    assert (max(1, arguments.n_gpu), arguments.world_size) == (1, 1)
    assert train.check_images_per_step(cfg, arguments) == 64


@pytest.mark.parametrize(
    ("devices", "processes", "accumulation", "images"),
    [(0, 1, 1, 64), (1, 1, 1, 64), (4, 1, 1, 256), (1, 2, 1, 128), (1, 32, 1, 2048), (1, 1, 4, 256), (1, 4, 2, 512)],
)
def test_the_number_is_the_one_the_trainer_computes(
    devices, processes, accumulation, images, tmp_path, allocation, real_trainer
):
    """A real `Trainer`, given the same arguments, counts the images of a step as the check does.

    The preset is told to expect `images`, so that the check passes and returns its count; the `Trainer`'s is
    `get_total_train_batch_size`, the number it logs as "Total train batch size". The allocation is simulated
    by setting `TrainingArguments.n_gpu` and `.world_size`, and this test is what makes that a simulation: the
    `Trainer` reads the first through `args.train_batch_size` when it is created and the second in
    `get_total_train_batch_size`, and multiplies by both.
    """
    allocation(devices=devices, processes=processes)
    cfg, arguments = launch(
        tmp_path, f"training_arguments.gradient_accumulation_steps={accumulation}", f"images_per_step={images}"
    )

    trainer = Trainer(model=torch.nn.Linear(2, 2), args=arguments, train_dataset=[], eval_dataset=[])

    assert arguments.train_batch_size == 64 * max(1, devices)
    assert trainer._train_batch_size == arguments.train_batch_size
    assert trainer.get_total_train_batch_size(arguments) == images
    assert train.check_images_per_step(cfg, arguments) == images


# ----------------------------------------------------------------------------------------
# The launches that are refused
# ----------------------------------------------------------------------------------------

# A launch that is refused: what it adds to the preset, the `n_gpu` of a process and the processes of the launch;
# then the per-device batch, the accumulation and the images a step would see, and what the refusal proposes
# (a per-device batch, and an accumulation when the launch's own has to be given up).
ACCUMULATION = "training_arguments.gradient_accumulation_steps"
REFUSED = {
    "four GPUs in one process": ((), 4, 1, (64, 1, 256), (16, None)),
    "two processes": ((), 1, 2, (64, 1, 128), (32, None)),
    "the 32 processes of scripts/train.sh": ((), 1, 32, (64, 1, 2048), (2, None)),
    "two batches accumulated": ((f"{ACCUMULATION}=2",), 1, 1, (64, 2, 128), (32, None)),
    "four batches accumulated, on a CPU": ((f"{ACCUMULATION}=4",), 0, 1, (64, 4, 256), (16, None)),
    "a smaller batch, on a CPU": (("training_arguments.per_device_train_batch_size=8",), 0, 1, (8, 1, 8), (64, None)),
    "an accumulation that does not divide 64": ((f"{ACCUMULATION}=3",), 1, 2, (64, 3, 384), (32, 1)),
    "no accumulation step at all": ((f"{ACCUMULATION}=0",), 1, 1, (64, 0, 0), (64, 1)),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_launch_that_gives_another_number_is_refused_with_the_batch_that_fits(case, tmp_path, allocation):
    """Each factor is named, and what the refusal proposes makes the same launch pass.

    The round trip is done as a user would do it: the proposed overrides are added to the command line of the
    launch that was refused, on the same allocation. The allocation of a row is simulated by setting
    `TrainingArguments.n_gpu` and `.world_size`, the two properties the `Trainer` multiplies the per-device
    batch by (`train_batch_size`, `get_total_train_batch_size`).
    """
    overrides, devices, processes, (batch, accumulation, images), (fitting_batch, fitting_accumulation) = REFUSED[case]
    proposed = [f"training_arguments.per_device_train_batch_size={fitting_batch}"]
    if fitting_accumulation is not None:
        proposed.append(f"{ACCUMULATION}={fitting_accumulation}")
    allocation(devices=devices, processes=processes)
    cfg, arguments = launch(tmp_path, *overrides)

    with pytest.raises(ValueError) as refusal:
        train.check_images_per_step(cfg, arguments)

    message = str(refusal.value)
    assert message.startswith(
        f"This launch would train with {images:,} images per optimizer step (per_device_train_batch_size {batch} x "
        f"{max(1, devices)} device(s) per process x {processes} process(es) x gradient_accumulation_steps {accumulation}), "
        + FIXED_AT_64
    ), message
    assert message.endswith(" " + UNCHECKED)
    assert OVERRIDE.findall(message) == proposed
    cfg, arguments = launch(tmp_path, *overrides, *proposed)
    assert train.check_images_per_step(cfg, arguments) == 64


def test_the_refusal_of_a_two_process_launch_word_for_word(tmp_path, allocation):
    """The whole message, for the launch that is the smallest to try on a real machine: `torchrun` with two processes.

    Simulated by setting `TrainingArguments.world_size` to 2 and `.n_gpu` to 1, what each of two processes
    with a GPU reports; the `Trainer` multiplies by the first in `get_total_train_batch_size`.
    """
    allocation(devices=1, processes=2)
    cfg, arguments = launch(tmp_path, experiment="paper_supervised_vit_l14")

    with pytest.raises(ValueError) as refusal:
        train.check_images_per_step(cfg, arguments)

    assert str(refusal.value) == (
        "This launch would train with 128 images per optimizer step (per_device_train_batch_size 64 x 1 device(s) per "
        "process x 2 process(es) x gradient_accumulation_steps 1), and the configuration fixes it at 64 (images_per_step; "
        "the paper's presets declare the batch size of Table 6 there). On 1 device(s) per process x 2 process(es) with "
        "gradient_accumulation_steps 1, use training_arguments.per_device_train_batch_size=32. images_per_step=null "
        "removes the check, and trains another recipe."
    )


def test_what_the_refusal_proposes_passes_on_every_allocation_that_can_give_64(tmp_path, allocation):
    """Over 120 launches: a proposed override always passes, and none is proposed where none exists.

    Five numbers of devices per process and six of processes, set as `TrainingArguments.n_gpu` and
    `.world_size` (the properties the `Trainer` multiplies by), and four of accumulation steps. Some of the
    combinations no launch produces (`n_gpu` is 1 in a distributed launch); the arithmetic is the same. The
    three answers of a refusal are each met: a per-device batch that fits, a per-device batch once the
    accumulation is given up, and the numbers of devices that divide 64 when this one does not.
    """
    preset = composed("paper_supervised_vit_b16", f"paths.output_dir={tmp_path}")
    answers = {"fits": 0, "fits without accumulation": 0, "cannot fit": 0}

    for devices, processes, accumulation in itertools.product((1, 2, 3, 4, 8), (1, 2, 4, 6, 32, 128), (1, 2, 3, 4)):
        allocation(devices=devices, processes=processes)
        cfg = preset.copy()
        cfg.training_arguments.gradient_accumulation_steps = accumulation
        arguments = hydra.utils.instantiate(cfg.training_arguments, _convert_="all")
        everywhere, where = devices * processes, (devices, processes, accumulation)
        if everywhere * accumulation == 1:
            assert train.check_images_per_step(cfg, arguments) == 64
            continue

        with pytest.raises(ValueError) as refusal:
            train.check_images_per_step(cfg, arguments)

        message = str(refusal.value)
        assert f"{64 * everywhere * accumulation:,} images per optimizer step" in message, where
        proposed = {
            key: int(value) for key, value in (override.split(".")[1].split("=") for override in OVERRIDE.findall(message))
        }
        if 64 % (everywhere * accumulation) == 0:
            answers["fits"] += 1
            assert proposed == {"per_device_train_batch_size": 64 // (everywhere * accumulation)}, where
        elif 64 % everywhere == 0:
            answers["fits without accumulation"] += 1
            assert proposed == {"per_device_train_batch_size": 64 // everywhere, "gradient_accumulation_steps": 1}, where
        else:
            answers["cannot fit"] += 1
            assert proposed == {}, where
            assert f"the number of devices over all processes, {everywhere} here, has to divide it" in message, where
            assert "(1, 2, 4, 8, 16, 32 or 64 do)" in message, where
            continue
        for key, value in proposed.items():
            cfg.training_arguments[key] = value
        arguments = hydra.utils.instantiate(cfg.training_arguments, _convert_="all")
        assert train.check_images_per_step(cfg, arguments) == 64, where

    assert all(answers.values()) and sum(answers.values()) == 119, answers


# ----------------------------------------------------------------------------------------
# What is not checked
# ----------------------------------------------------------------------------------------


def test_a_run_that_does_not_train_is_not_checked(tmp_path, allocation, caplog):
    """`do_train=false` evaluates a model: no optimizer step is taken, on however many processes.

    Here 32, simulated by setting `TrainingArguments.world_size`, which the `Trainer` multiplies by in
    `get_total_train_batch_size`: a number a training launch is refused on.
    """
    allocation(devices=1, processes=32)
    cfg, arguments = launch(tmp_path, "training_arguments.do_train=false", "training_arguments.auto_find_batch_size=true")

    with caplog.at_level(logging.INFO, logger="planktonzilla.train"):
        assert train.check_images_per_step(cfg, arguments) is None

    assert lines_of_train(caplog) == [
        "The images per optimizer step are not checked: this run does not train (training_arguments.do_train=false)."
    ]


@pytest.mark.parametrize(
    ("experiment", "overrides"),
    [("default", ()), ("base_lensless", ()), ("paper_supervised_vit_b16", ("images_per_step=null",))],
    ids=["experiment=default", "experiment=base_lensless", "a preset with images_per_step=null"],
)
def test_a_configuration_without_the_key_is_not_checked(experiment, overrides, tmp_path, allocation, caplog):
    """Nothing is asked of a configuration that fixes no number: not the allocation, not the options, not a log line.

    Two experiments that were there before the key, on four GPUs in each of 32 processes and with the option a
    preset is refused for, and a preset whose key was taken away on the command line. The allocation is
    simulated by setting `TrainingArguments.n_gpu` to 4 and `.world_size` to 32, where the `Trainer` reads it.
    """
    allocation(devices=4, processes=32)
    cfg, arguments = launch(tmp_path, *overrides, "training_arguments.auto_find_batch_size=true", experiment=experiment)
    assert cfg.get("images_per_step") is None and arguments.do_train is True

    with caplog.at_level(logging.DEBUG, logger="planktonzilla.train"):
        assert train.check_images_per_step(cfg, arguments) is None

    assert lines_of_train(caplog) == []


def test_another_experiment_is_checked_once_it_is_given_the_key(tmp_path, allocation):
    """The check belongs to the key, not to the presets: an experiment given `images_per_step` is held to it.

    `experiment=default` trains with 16 images per device. Told to see 64 images a step, it is accepted on four
    GPUs in one process and refused on one, with the batch that one GPU needs. The GPUs are simulated by
    setting `TrainingArguments.n_gpu`, which the `Trainer` multiplies the per-device batch by
    (`train_batch_size`). On the command line the key is added with `+images_per_step=64`; the test writes
    `++`, which adds the key or replaces it, so that it holds whether or not `configs/train.yaml` declares it.
    """
    allocation(devices=4, processes=1)
    cfg, arguments = launch(tmp_path, "++images_per_step=64", experiment="default")
    assert arguments.per_device_train_batch_size == 16
    assert train.check_images_per_step(cfg, arguments) == 64

    allocation(devices=1, processes=1)
    cfg, arguments = launch(tmp_path, "++images_per_step=64", experiment="default")
    with pytest.raises(ValueError) as refusal:
        train.check_images_per_step(cfg, arguments)

    assert str(refusal.value).startswith(
        "This launch would train with 16 images per optimizer step (per_device_train_batch_size 16 x 1 device(s) per "
        "process x 1 process(es) x gradient_accumulation_steps 1), " + FIXED_AT_64
    )
    assert OVERRIDE.findall(str(refusal.value)) == ["training_arguments.per_device_train_batch_size=64"]


# ----------------------------------------------------------------------------------------
# The options that take the number out of what can be read before the run
# ----------------------------------------------------------------------------------------


def test_auto_find_batch_size_is_refused_because_it_lowers_the_batch_without_stopping(tmp_path, allocation):
    """With the key, `auto_find_batch_size=true` is refused on an allocation that would otherwise pass.

    The allocation is one process on one GPU: `TrainingArguments.n_gpu` and `.world_size`, which the `Trainer`
    multiplies the per-device batch by, are both set to 1.
    Why: `Trainer.train` runs its loop through `transformers.trainer_utils.find_executable_batch_size`, which,
    when the option is set, starts the loop again with a smaller batch each time a step runs out of memory.
    Shown here with that function and a step that does not fit above 50 images: it ends at 45, after four
    tries, and nothing was raised.
    """
    from transformers.trainer_utils import find_executable_batch_size

    allocation(devices=1, processes=1)
    cfg, arguments = launch(tmp_path, "training_arguments.auto_find_batch_size=true")

    with pytest.raises(ValueError) as refusal:
        train.check_images_per_step(cfg, arguments)

    assert str(refusal.value) == (
        "The configuration fixes the images per optimizer step at 64 (images_per_step), and "
        "training_arguments.auto_find_batch_size=true lets the Trainer lower the batch each time a step runs out of memory, "
        "without stopping: the number is then not known before the run. Use training_arguments.auto_find_batch_size=false. "
        "images_per_step=null removes the check, and trains another recipe."
    )
    cfg, arguments = launch(tmp_path, "training_arguments.auto_find_batch_size=false")
    assert train.check_images_per_step(cfg, arguments) == 64

    tried = []

    def loop(batch_size):
        tried.append(batch_size)
        if batch_size > 50:
            raise RuntimeError("CUDA out of memory.")
        return batch_size

    assert find_executable_batch_size(loop, 64, auto_find_batch_size=True)() == 45
    assert tried == [64, 57, 51, 45]


def test_split_batches_is_refused_because_the_processes_then_share_one_batch(tmp_path, allocation):
    """`accelerator_config.split_batches` can be set from the configuration, and changes what a process draws.

    Why it is refused and not counted: the `Trainer` hands the option to accelerate, which then gives each of
    two processes half of a batch of 64 where it would have given each a batch of 64. The `Trainer`'s own
    count does not know of it. The same step is written without the option, with the per-device batch.
    The refusal does not depend on the allocation: `TrainingArguments.n_gpu` and `.world_size`, which the
    `Trainer` multiplies by, are set to 1, and the two processes are accelerate's own argument further down.
    """
    from accelerate.data_loader import prepare_data_loader
    from torch.utils.data import DataLoader

    allocation(devices=1, processes=1)
    cfg, arguments = launch(tmp_path, "+training_arguments.accelerator_config={split_batches:true}")
    assert arguments.accelerator_config.split_batches is True

    with pytest.raises(ValueError) as refusal:
        train.check_images_per_step(cfg, arguments)

    assert str(refusal.value) == (
        "The configuration fixes the images per optimizer step at 64 (images_per_step), and "
        "training_arguments.accelerator_config.split_batches=true makes the processes of a launch share one batch instead "
        "of drawing one each, which this check does not count. Leave it false, and give each process its part with "
        "training_arguments.per_device_train_batch_size. images_per_step=null removes the check, and trains another recipe."
    )

    def first_batches(split_batches):
        loaders = (
            prepare_data_loader(
                DataLoader(list(range(256)), batch_size=64),
                device=torch.device("cpu"),
                num_processes=2,
                process_index=index,
                split_batches=split_batches,
                put_on_device=False,
            )
            for index in range(2)
        )
        return [len(next(iter(loader))) for loader in loaders]

    assert first_batches(split_batches=False) == [64, 64]
    assert first_batches(split_batches=True) == [32, 32]


def test_an_accumulation_given_to_accelerate_is_refused_because_the_trainer_copies_it_later(tmp_path, allocation, real_trainer):
    """`accelerator_config.gradient_accumulation_kwargs.num_steps` becomes `gradient_accumulation_steps` in the `Trainer`.

    The check reads the arguments before the `Trainer` exists, and would count one step where four are
    accumulated: shown with a real `Trainer`, whose creation changes the arguments it was given. One process
    on one GPU: `TrainingArguments.n_gpu` and `.world_size`, which that `Trainer` multiplies by, are set to 1.
    """
    allocation(devices=1, processes=1)
    option = "+training_arguments.accelerator_config={gradient_accumulation_kwargs:{num_steps:4}}"
    cfg, arguments = launch(tmp_path, option)
    assert arguments.gradient_accumulation_steps == 1

    with pytest.raises(ValueError) as refusal:
        train.check_images_per_step(cfg, arguments)

    assert str(refusal.value) == (
        "The configuration fixes the images per optimizer step at 64 (images_per_step), and "
        "training_arguments.accelerator_config.gradient_accumulation_kwargs.num_steps replaces gradient_accumulation_steps "
        "when the Trainer is created, after this check. Give the accumulation as "
        "training_arguments.gradient_accumulation_steps. images_per_step=null removes the check, and trains another recipe."
    )

    trainer = Trainer(model=torch.nn.Linear(2, 2), args=arguments, train_dataset=[], eval_dataset=[])
    assert arguments.gradient_accumulation_steps == 4
    assert trainer.get_total_train_batch_size(arguments) == 256


@pytest.mark.parametrize(
    "option", ["training_arguments.auto_find_batch_size=true", "+training_arguments.accelerator_config={split_batches:true}"]
)
def test_the_refused_options_are_left_to_a_run_that_does_not_train(option, tmp_path, allocation):
    """They change the batch of training only, so an evaluation that sets one is not stopped for it.

    One process on one GPU, simulated by setting `TrainingArguments.n_gpu` and `.world_size` to 1.
    """
    allocation(devices=1, processes=1)
    cfg, arguments = launch(tmp_path, option, "training_arguments.do_train=false")

    assert train.check_images_per_step(cfg, arguments) is None


@pytest.mark.parametrize("value", [0, -64, 64.0, "64", True])
def test_a_declared_number_that_is_not_a_count_of_images_is_refused(value, tmp_path, allocation):
    """`images_per_step=64.0`, or a number in quotes, would never equal the count of a launch.

    The refusal says that the key is wrong, where the comparison would have blamed the batch. On an
    allocation that gives 64 (`TrainingArguments.n_gpu` and `.world_size` set to 1, as the `Trainer` reads them).
    """
    allocation(devices=1, processes=1)
    _, arguments = launch(tmp_path)

    with pytest.raises(ValueError, match="images_per_step is a positive whole number of images, or null for no check: got "):
        train.check_images_per_step(OmegaConf.create({"images_per_step": value}), arguments)


# ----------------------------------------------------------------------------------------
# When the check runs
# ----------------------------------------------------------------------------------------


@pytest.fixture
def run(monkeypatch, tmp_path, caplog):
    """Call `train.train` with everything slow replaced by a stand-in that notes it was asked for.

    The dataset wrapper, the model and the `Trainer` are stand-ins; the environment check and `set_seed` are
    noted and not run, so that the test neither logs in to the Hub nor seeds the process. The
    `TrainingArguments` are real, instantiated by `train` itself from the composed configuration, through the
    real `hydra.utils.instantiate`. Gives back, for a call `run(experiment, *overrides)`: the events in their
    order, the lines `planktonzilla.train` logged, the `TrainingArguments` created, the ones the `Trainer` was
    given, and the `ValueError` the launch was refused with, if it was.
    """
    from planktonzilla.utils import hydra as task_utilities

    instantiate = hydra.utils.instantiate

    def call(experiment: str, *overrides: str) -> SimpleNamespace:
        events: list[str] = []
        created: list[TrainingArguments] = []
        given: list[TrainingArguments] = []

        dataset_stand_in = SimpleNamespace(
            name=str(tmp_path),
            id2label={0: "animalia", 1: "chromista"},
            label2id={"animalia": 0, "chromista": 1},
            val_split_name="validation",
            test_split_name="test",
            cls_num_list=[1, 1],
            transform=None,
            dataset={"train": [], "validation": [], "test": []},
            prepare_datasets=lambda augmentation: events.append("data splits prepared"),
        )

        class TrainerStandIn:
            def __init__(self, **options):
                events.append("trainer created")
                given.append(options["args"])

            def train(self):
                events.append("training")
                return SimpleNamespace(metrics={"train_loss": 0.5})

            def evaluate(self, dataset, metric_key_prefix):
                events.append(f"evaluation ({metric_key_prefix})")
                return {f"{metric_key_prefix}_f1": 1.0}

        def noting_instantiate(config, *arguments, **options):
            if config is not None and config.get("_target_") == "planktonzilla.dataset.DatasetWrapper":
                events.append("dataset wrapper instantiated")
                return dataset_stand_in
            instance = instantiate(config, *arguments, **options)
            if isinstance(instance, TrainingArguments):
                events.append("training arguments instantiated")
                created.append(instance)
            return instance

        def build_model(cfg, id2label, label2id):
            events.append("model built")
            return SimpleNamespace(name_or_path="stand-in/model")

        monkeypatch.setattr(hydra.utils, "instantiate", noting_instantiate)
        monkeypatch.setattr(train, "validate_environment", lambda cfg=None: events.append("environment validated"))
        monkeypatch.setattr(train, "set_seed", lambda seed, deterministic=False: events.append("seed set"))
        monkeypatch.setattr(train, "build_model", build_model)
        monkeypatch.setattr(train, "Trainer", TrainerStandIn)
        monkeypatch.setattr(task_utilities, "close_loggers", lambda: None)
        cfg = composed(
            experiment,
            f"paths.output_dir={tmp_path}",
            f"dataset.name={tmp_path}",
            "extras.print_config=false",
            "extras.enforce_tags=false",
            "extras.ignore_warnings=false",
            *overrides,
        )
        caplog.clear()
        refusal = None
        with caplog.at_level(logging.INFO, logger="planktonzilla.train"):
            try:
                train.train(cfg)
            except ValueError as error:
                refusal = error
        monkeypatch.setattr(hydra.utils, "instantiate", instantiate)
        return SimpleNamespace(events=events, lines=lines_of_train(caplog), created=created, given=given, refusal=refusal)

    return call


AS_BEFORE = [
    "environment validated",
    "seed set",
    "dataset wrapper instantiated",
    "data splits prepared",
    "model built",
    "training arguments instantiated",
    "trainer created",
    "training",
    "evaluation (val)",
]


@pytest.mark.parametrize(
    ("devices", "processes", "images"), [(4, 1, "256"), (1, 32, "2,048")], ids=["four GPUs", "32 processes"]
)
def test_a_refused_launch_has_prepared_no_dataset_and_built_no_model(devices, processes, images, run, allocation):
    """The refusal comes before the dataset is prepared and the model built, and after the seed.

    `train` is called whole. The allocation is simulated by setting `n_gpu` (4) or `world_size` (32) on the
    class `TrainingArguments`, so that the arguments `train` creates itself report it, as the `Trainer` would
    read it. All `train` has done when it refuses is validate the environment, seed, and create the
    `TrainingArguments` the check reads: no dataset wrapper was asked for, no split prepared, no model built,
    and the `Trainer` was given nothing.
    """
    allocation(devices=devices, processes=processes)

    launched = run("paper_supervised_vit_b16")

    assert f"This launch would train with {images} images per optimizer step" in str(launched.refusal)
    assert launched.events == ["environment validated", "seed set", "training arguments instantiated"]
    assert launched.lines == [COUNTING]
    assert launched.given == []


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_a_preset_that_passes_goes_on_as_it_did_before_the_check(name, run, allocation):
    """The check adds one creation of `TrainingArguments` and two log lines, at the start, and changes nothing after.

    Compared with the same preset run with `images_per_step=null`, which takes the path every configuration
    took before the key existed: the same events in the same order after the check, the same lines, and the
    `Trainer` is given the arguments created where they always were, not the ones the check read. Those two
    hold the same batch, the same accumulation and the same options. One process on one GPU, simulated by
    setting `n_gpu` and `world_size` to 1 on the class `TrainingArguments`, where the `Trainer` reads them.
    """
    allocation(devices=1, processes=1)

    unchecked = run(name, "images_per_step=null")
    checked = run(name)

    assert unchecked.refusal is None and checked.refusal is None
    assert unchecked.events == AS_BEFORE
    assert checked.events == [*AS_BEFORE[:2], "training arguments instantiated", *AS_BEFORE[2:]]
    assert checked.lines[:2] == [
        COUNTING,
        "Images per optimizer step: 64 (per_device_train_batch_size 64 x 1 device(s) per process x 1 process(es) x "
        "gradient_accumulation_steps 1), as the configuration fixes it (images_per_step).",
    ]
    assert checked.lines[2:] == unchecked.lines and len(unchecked.lines) >= 10
    assert not [line for line in unchecked.lines if "mages per optimizer step" in line or "images_per_step" in line]
    read, used = checked.created
    assert checked.given == [used] and read is not used

    def what_the_check_reads(arguments):
        return (
            arguments.per_device_train_batch_size,
            arguments.gradient_accumulation_steps,
            arguments.train_batch_size,
            arguments.auto_find_batch_size,
            arguments.do_train,
            arguments.accelerator_config.to_dict(),
        )

    assert what_the_check_reads(read) == what_the_check_reads(used)


def test_a_preset_that_only_evaluates_is_let_through_on_any_allocation(run, allocation):
    """`train` called whole with `do_train=false`, on the 32 processes a training launch is refused on.

    The arguments are counted, the log says that nothing is checked, and the run goes on to its `Trainer`.
    The 32 processes are `world_size` set on the class `TrainingArguments`, where the `Trainer` reads it.
    """
    allocation(devices=1, processes=32)

    launched = run("paper_supervised_vit_b16", "training_arguments.do_train=false")

    assert launched.refusal is None
    assert launched.lines[:2] == [
        COUNTING,
        "The images per optimizer step are not checked: this run does not train (training_arguments.do_train=false).",
    ]
    assert launched.events == [*AS_BEFORE[:2], "training arguments instantiated", *AS_BEFORE[2:7]]


@pytest.mark.parametrize("experiment", ["default", "base_lensless", "test"])
def test_a_configuration_without_the_key_runs_in_the_order_it_always_did(experiment, run, allocation):
    """On an allocation a preset is refused on, an experiment without the key does what it did, in the same order.

    One creation of `TrainingArguments`, after the dataset and the model, and no line about the images of a
    step. This held before the check existed: it is the guarantee that the check is nobody else's business.
    The allocation is `n_gpu` 4 and `world_size` 32 set on the class `TrainingArguments`, where the `Trainer`
    reads them.
    """
    allocation(devices=4, processes=32)

    launched = run(experiment)

    assert launched.refusal is None
    assert launched.events == AS_BEFORE
    assert launched.given == launched.created and len(launched.created) == 1
    assert not [line for line in launched.lines if "mages per optimizer step" in line or "images_per_step" in line]


def test_a_declared_number_that_is_not_a_count_of_images_stops_the_launch(run):
    """`train` called whole: a declared 0 is refused by the check, and not taken for a configuration without the key."""
    launched = run("paper_supervised_vit_b16", "images_per_step=0")

    assert "images_per_step is a positive whole number of images, or null for no check: got 0." in str(launched.refusal)
    assert launched.events == ["environment validated", "seed set", "training arguments instantiated"]
    assert launched.given == []
