"""
(c) Inria

Tests for ``scripts/train_clip_paper.sh``, the SLURM launcher of the paper's CLIP fine-tunings.

No test can submit a job. What can be checked without a cluster is what the script would start:
it is run here with ``srun`` and ``scontrol`` replaced by two files of a few lines, the first of
which prints its arguments instead of starting them. That pins the command line of an allocation
(processes per node, nodes, batch size per GPU), and the arguments after ``-m`` are then handed to
the front-end's own dry run, so that the launcher and ``pz_train_clip`` cannot drift apart.
"""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from planktonzilla.clip_train import hydra_main

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "train_clip_paper.sh"
MODULE = "planktonzilla.clip_train.hydra_main"
# What an allocation is asked with on every cluster. Anything else names a site: an account, a
# partition, a QOS, a kind of node.
PORTABLE_DIRECTIVES = {"job-name", "nodes", "ntasks-per-node", "gres", "cpus-per-task", "hint", "time", "output"}


@pytest.fixture()
def cluster(tmp_path):
    """Stand-ins for the two SLURM commands the launcher calls, first on the PATH it is run with.

    ``srun`` prints the command it is given, one argument a line, and starts nothing;
    ``scontrol`` names the nodes of the allocation.
    """
    commands = tmp_path / "bin"
    commands.mkdir()
    (commands / "srun").write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    (commands / "scontrol").write_text("#!/bin/bash\necho node-a\necho node-b\n", encoding="utf-8")
    for command in commands.iterdir():
        command.chmod(0o755)
    return {
        "PATH": f"{commands}{os.pathsep}{os.environ['PATH']}",
        "SLURM_SUBMIT_DIR": str(tmp_path),
        "SLURM_JOB_NODELIST": "node-[a-b]",
    }


def _submit(cluster, *arguments, **allocation):
    """Run the launcher as SLURM would in an allocation, and return the finished process."""
    environment = {**cluster, **{name: str(value) for name, value in allocation.items()}}
    return subprocess.run(
        ["bash", str(LAUNCHER), *arguments], env=environment, capture_output=True, text=True, timeout=60, check=False
    )


def _write_export(root):
    """An export of two training shards and one validation shard, with their counts."""
    for split, count in (("train", 2), ("validation", 1)):
        (root / split).mkdir(parents=True)
        names = [f"shard_{index:05d}.tar" for index in range(count)]
        for name in names:
            (root / split / name).touch()
        (root / split / "sizes.json").write_text(json.dumps(dict.fromkeys(names, 1000)), encoding="utf-8")
    return root


def test_the_launcher_is_a_shell_script_bash_can_read():
    """A syntax error shows only once the job has waited in the queue."""
    checked = subprocess.run(["bash", "-n", str(LAUNCHER)], capture_output=True, text=True, timeout=60, check=False)

    assert checked.returncode == 0, checked.stderr


def test_the_launcher_asks_for_nothing_that_belongs_to_one_cluster():
    """The authors' launcher carried their account, partition and QOS: nobody else could submit it."""
    directives = re.findall(r"^#SBATCH\s+--([a-z-]+)", LAUNCHER.read_text(encoding="utf-8"), flags=re.MULTILINE)

    assert directives, "the allocation of the paper is written in the script"
    assert set(directives) <= PORTABLE_DIRECTIVES


@pytest.mark.parametrize(
    ("nodes", "gpus_per_node", "batch_size"),
    [(16, 4, 256), (8, 8, 256), (8, 4, 512), (2, 4, 2048), (1, 1, 16384)],
)
def test_the_batch_size_per_gpu_follows_from_the_allocation(cluster, nodes, gpus_per_node, batch_size):
    """256 per GPU is the paper's batch on 64 GPUs only: on another allocation it would train another recipe."""
    submitted = _submit(
        cluster, "clip_pretrain=paper_vit_b16_openai", SLURM_JOB_NUM_NODES=nodes, SLURM_GPUS_ON_NODE=gpus_per_node
    )

    assert submitted.returncode == 0, submitted.stderr
    started = submitted.stdout.splitlines()
    assert started[started.index("torchrun") + 1 : started.index("-m")] == [
        f"--nproc_per_node={gpus_per_node}",
        f"--nnodes={nodes}",
        "--rdzv_backend=c10d",
        "--rdzv_endpoint=node-a:29501",
    ]
    assert f"clip_pretrain.batch_size={batch_size}" in started
    assert nodes * gpus_per_node * batch_size == 16384


def test_the_arguments_of_the_launcher_are_passed_on_and_win(cluster):
    """Accumulating on fewer GPUs is done by overriding the batch size: the override has to come after the launcher's."""
    given = [
        "clip_pretrain=paper_vit_l14_laion2b",
        "clip_pretrain.batch_size=512",
        "clip_pretrain.accum_freq=4",
        "shards_dir=/a b/c",
    ]

    submitted = _submit(cluster, *given, SLURM_JOB_NUM_NODES=2, SLURM_GPUS_ON_NODE=4)

    overrides = submitted.stdout.splitlines()
    overrides = overrides[overrides.index(MODULE) + 1 :]
    assert overrides[-4:] == given, "each argument arrives whole, a path with a space too"
    assert overrides.index("clip_pretrain.batch_size=2048") < overrides.index("clip_pretrain.batch_size=512")


@pytest.mark.parametrize(
    ("member", "allocation", "extra"),
    [
        ("paper_vit_b16_openai", {"SLURM_JOB_NUM_NODES": 16, "SLURM_GPUS_ON_NODE": 4}, []),
        ("paper_vit_l14_bioclip2", {"SLURM_JOB_NUM_NODES": 4, "SLURM_GPUS_ON_NODE": 8}, []),
        (
            "paper_vit_l14_laion2b",
            {"SLURM_JOB_NUM_NODES": 2, "SLURM_GPUS_ON_NODE": 4},
            ["clip_pretrain.batch_size=512", "clip_pretrain.accum_freq=4"],
        ),
    ],
)
def test_what_the_launcher_starts_is_a_launch_the_front_end_accepts(
    cluster, tmp_path, monkeypatch, capsys, member, allocation, extra
):
    """The launcher writes Hydra overrides by hand: a key the front-end does not have fails on every node of the job."""
    export = _write_export(tmp_path / "clip")
    submitted = _submit(cluster, f"clip_pretrain={member}", f"shards_dir={export}", *extra, **allocation)
    overrides = submitted.stdout.splitlines()
    overrides = overrides[overrides.index(MODULE) + 1 :]
    # The world size torchrun gives each of the processes it starts.
    monkeypatch.setenv("WORLD_SIZE", str(allocation["SLURM_JOB_NUM_NODES"] * allocation["SLURM_GPUS_ON_NODE"]))

    status = hydra_main.main([*overrides, "dry_run=true"])

    printed = capsys.readouterr().out
    assert status == 0
    assert "Global batch: 16,384." in printed
    assert "--report-to wandb" in printed, "a job of this size must log its metrics"


def test_an_allocation_that_cannot_give_the_global_batch_is_refused_before_anything_starts(cluster):
    """On 12 GPUs no batch size gives 16,384: better one line at submission than 12 refusals in the job's output."""
    submitted = _submit(cluster, "clip_pretrain=paper_vit_b16_openai", SLURM_JOB_NUM_NODES=3, SLURM_GPUS_ON_NODE=4)

    assert submitted.returncode == 1
    assert "12 GPUs (3 nodes of 4) do not divide the global batch of 16384" in submitted.stderr
    assert submitted.stdout == "", "nothing was started"


def test_the_number_of_gpus_per_node_can_be_given_where_slurm_does_not_say_it(cluster):
    """Not every SLURM sets SLURM_GPUS_ON_NODE: the launcher must not then assume the allocation of the paper."""
    submitted = _submit(cluster, "clip_pretrain=paper_vit_b16_openai", SLURM_JOB_NUM_NODES=4, PZ_GPUS_PER_NODE=2)

    assert submitted.returncode == 0, submitted.stderr
    assert {"--nproc_per_node=2", "--nnodes=4", "clip_pretrain.batch_size=2048"} <= set(submitted.stdout.splitlines())


@pytest.mark.parametrize("arguments", [[], ["clip_pretrain.epochs=1"]])
def test_a_submission_without_a_member_is_refused(cluster, arguments):
    """Without a member the front-end trains its default model, EVA02 from scratch: 64 GPUs for none of the paper's runs."""
    submitted = _submit(cluster, *arguments, SLURM_JOB_NUM_NODES=16, SLURM_GPUS_ON_NODE=4)

    assert submitted.returncode == 2
    assert "usage: sbatch scripts/train_clip_paper.sh clip_pretrain=<member" in submitted.stderr
    assert submitted.stdout == ""


def test_a_submission_with_two_members_is_refused(cluster):
    """Hydra keeps the last of two choices of a group and says nothing: a job meant for two runs would train one."""
    submitted = _submit(
        cluster,
        "clip_pretrain=paper_vit_b16_openai",
        "clip_pretrain=paper_vit_l14_bioclip2",
        SLURM_JOB_NUM_NODES=16,
        SLURM_GPUS_ON_NODE=4,
    )

    assert submitted.returncode == 2
    assert "usage: sbatch scripts/train_clip_paper.sh clip_pretrain=<member" in submitted.stderr
    assert "2 were given" in submitted.stderr
    assert submitted.stdout == "", "nothing was started"


@pytest.mark.parametrize(
    "arguments",
    [
        ["clip_pretrain=paper_vit_b16_openai", "+clip_pretrain=paper_vit_l14_laion2b"],
        ["+clip_pretrain=paper_vit_l14_laion2b", "clip_pretrain=paper_vit_b16_openai"],
        ["+clip_pretrain=paper_vit_l14_laion2b"],
    ],
    ids=["after a plain member", "before a plain member", "alone"],
)
def test_a_member_appended_with_a_plus_is_refused(cluster, arguments):
    """Beside a plain member Hydra drops it without a word; alone, Hydra refuses it in each of the 64 processes."""
    submitted = _submit(cluster, *arguments, SLURM_JOB_NUM_NODES=16, SLURM_GPUS_ON_NODE=4)

    assert submitted.returncode == 2
    assert "one member a job, written without a plus" in submitted.stderr
    assert f"{len(arguments)} were given" in submitted.stderr
    assert submitted.stdout == "", "nothing was started"


def test_a_key_of_the_member_is_not_taken_for_a_second_member(cluster):
    """`clip_pretrain.epochs=1` and `+clip_pretrain.cache_dir=...` change the member chosen: counted, they would refuse it."""
    submitted = _submit(
        cluster,
        "clip_pretrain=paper_vit_b16_openai",
        "clip_pretrain.epochs=1",
        "+clip_pretrain.cache_dir=/a/cache",
        SLURM_JOB_NUM_NODES=16,
        SLURM_GPUS_ON_NODE=4,
    )

    assert submitted.returncode == 0, submitted.stderr
    assert submitted.stdout.splitlines()[-3:] == [
        "clip_pretrain=paper_vit_b16_openai",
        "clip_pretrain.epochs=1",
        "+clip_pretrain.cache_dir=/a/cache",
    ]


@pytest.mark.parametrize(
    ("allocation", "seen"),
    [
        # What sbatch sets in the job for `--cpus-per-task=96`.
        ({"SLURM_CPUS_PER_TASK": 96}, "96"),
        # Set already, by the site or on purpose: kept.
        ({"SLURM_CPUS_PER_TASK": 96, "SRUN_CPUS_PER_TASK": 48}, "48"),
        # An allocation asked without --cpus-per-task: nothing to pass on.
        ({}, "not set"),
    ],
    ids=["from the batch script", "set already", "not asked"],
)
def test_the_cpus_of_the_batch_script_are_passed_on_to_the_step(cluster, tmp_path, allocation, seen):
    """srun of SLURM 22.05 and 23.02 reads SRUN_CPUS_PER_TASK alone: without it the step asks one CPU for a node's processes."""
    (tmp_path / "bin" / "srun").write_text(
        '#!/bin/bash\necho "cpus of a task: ${SRUN_CPUS_PER_TASK:-not set}"\n', encoding="utf-8"
    )

    submitted = _submit(cluster, "clip_pretrain=paper_vit_b16_openai", SLURM_JOB_NUM_NODES=16, **allocation)

    assert submitted.returncode == 0, submitted.stderr
    assert submitted.stdout == f"cpus of a task: {seen}\n"


def test_the_launcher_says_it_is_a_batch_script_when_run_outside_an_allocation(cluster):
    """Run with bash on a login node, it must not start 64 processes there, nor fail on an unset variable alone."""
    submitted = _submit(cluster, "clip_pretrain=paper_vit_b16_openai")

    assert submitted.returncode != 0
    assert "submit it with sbatch" in submitted.stderr
    assert submitted.stdout == ""


def test_the_environment_of_the_site_is_set_up_by_the_file_named(cluster, tmp_path):
    """Modules and virtual environments differ by site: they come from a file of the user, sourced before the launch."""
    setup = tmp_path / "site.sh"
    # As a `module load` or an `activate` does, it reads a variable that is not set.
    setup.write_text('export SITE_READY="yes${NOT_SET_ANYWHERE}"\n', encoding="utf-8")
    (tmp_path / "bin" / "srun").write_text('#!/bin/bash\necho "site ready: $SITE_READY"\n', encoding="utf-8")

    submitted = _submit(cluster, "clip_pretrain=paper_vit_b16_openai", SLURM_JOB_NUM_NODES=16, PZ_ENV_SETUP=setup)

    assert submitted.returncode == 0, submitted.stderr
    assert submitted.stdout == "site ready: yes\n"
