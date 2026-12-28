"""
(c) Inria

The contrastive CLIP chain of the paper, end to end, on a CPU and in a few seconds.

Each of the paper's four fine-tunings is three commands (arXiv:2606.00080, section 3.1):
``pz_train_clip clip_pretrain=<member>``, ``pz_select_clip_checkpoint <run>`` and
``pz_export_clip <run>``. The tests of each command pin what it does alone; this one runs the three
in a row on shards written by the repository's own shard writer, with the configuration of a
paper member in which only the sizes are changed: a model of one layer, 32 training images, two
epochs. It trains nothing worth a score. It shows that the commands still fit together: that
upstream's training loop accepts the arguments of the member and reads the shards, that every
epoch is validated and saved where the selection looks for it, and that the folder exported is
the checkpoint selected.

The training runs in a process of its own, as the command does: upstream's ``main`` configures
logging, seeds and its own modules for the whole process.
"""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open_clip
import pytest
import torch
from datasets import ClassLabel, Dataset, DatasetDict, Features
from datasets import Image as ImageFeature
from PIL import Image

from planktonzilla.clip_train import export, select
from planktonzilla.planktonzilla_dataset.save_planktonzilla_for_clip import export_to_tar_shards

REPOSITORY = Path(__file__).resolve().parents[1]

# Captions as the paper's are: the lineage of a class, which stops at the rank it was identified to.
LINEAGES = (
    "Animalia Arthropoda Copepoda Calanoida Calanidae Calanus finmarchicus",
    "Animalia Arthropoda Copepoda Calanoida",
    "Chromista Ochrophyta Bacillariophyceae Chaetocerotanae Chaetocerotaceae Chaetoceros",
    "Chromista Myzozoa Dinophyceae",
)
SPLIT_SIZES = {"train": 32, "validation": 12}
SHARD_SIZE = 8
# The text tower keeps the context length and the vocabulary of CLIP: the captions go through its tokenizer.
TINY_MODEL = {
    "embed_dim": 32,
    "vision_cfg": {"image_size": 32, "layers": 1, "width": 32, "patch_size": 16, "head_width": 16},
    "text_cfg": {"context_length": 77, "vocab_size": 49408, "width": 32, "heads": 2, "layers": 1},
}


@dataclass
class Chain:
    """A training of the smoke test: how it was launched, how it ended, and the directory of its run."""

    command: list[str]
    environment: dict[str, str]
    directory: Path
    training: subprocess.CompletedProcess
    run_dir: Path


def _launch(command, environment, directory):
    return subprocess.run(command, cwd=directory, env=environment, capture_output=True, text=True, timeout=600, check=False)


def _toy_split(count, seed):
    """`count` small images of the four lineages in turn, each tinted by its class; one in five is grayscale."""
    generator = np.random.default_rng(seed)
    images, labels = [], []
    for index in range(count):
        label = index % len(LINEAGES)
        pixels = generator.integers(0, 60, size=(40 + 4 * label, 48, 3), dtype=np.uint8)
        pixels[..., label % 3] += 150
        image = Image.fromarray(pixels)
        images.append(image.convert("L") if index % 5 == 0 else image)
        labels.append(label)
    features = Features({"image": ImageFeature(), "label": ClassLabel(names=list(LINEAGES))})
    return Dataset.from_dict({"image": images, "label": labels}, features=features)


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """Export toy shards, then train two epochs on them with `pz_train_clip`, once for the tests of this file."""
    root = tmp_path_factory.mktemp("clip_chain")

    splits = DatasetDict({split: _toy_split(count, seed) for seed, (split, count) in enumerate(SPLIT_SIZES.items())})
    export_to_tar_shards(splits, output_dir=str(root / "shards"), shard_size=SHARD_SIZE)
    # The counts `pz_paper export-clip` writes beside its shards, and that script does not.
    for split, count in SPLIT_SIZES.items():
        sizes = {
            f"shard_{index:05d}.tar": min(SHARD_SIZE, count - start) for index, start in enumerate(range(0, count, SHARD_SIZE))
        }
        (root / "shards" / split / "sizes.json").write_text(json.dumps(sizes), encoding="utf-8")

    (root / "tiny").mkdir()
    (root / "tiny" / "open_clip_config.json").write_text(json.dumps({"model_cfg": TINY_MODEL}), encoding="utf-8")

    command = [
        sys.executable,
        "-m",
        "planktonzilla.clip_train.hydra_main",
        "clip_pretrain=paper_vit_b16_openai",
        # What is changed of the member: the sizes, and nothing of the recipe.
        f"clip_pretrain.model=local-dir:{root / 'tiny'}",
        "clip_pretrain.pretrained=null",
        "clip_pretrain.name=smoke",
        f"shards_dir={root / 'shards'}",
        "global_batch_size=8",
        "clip_pretrain.batch_size=8",
        "clip_pretrain.epochs=2",
        "clip_pretrain.warmup=2",
        "clip_pretrain.save_frequency=1",
        "clip_pretrain.workers=0",
        "clip_pretrain.precision=fp32",
        "+clip_pretrain.device=cpu",
        f"paths.log_dir={root / 'logs'}",
    ]
    # A closed environment, as conftest closes the process of the tests: no launcher's world size to make
    # the run a distributed one, no credential, the Hub and wandb switched off. One thread is all a model
    # of this size uses, and what keeps the run short on a busy machine.
    environment = {
        name: os.environ[name] for name in ("PATH", "LD_LIBRARY_PATH", "PYTHONDONTWRITEBYTECODE") if name in os.environ
    }
    environment |= {
        "HOME": str(root),
        "PYTHONPATH": str(REPOSITORY),
        "HF_HUB_OFFLINE": "1",
        "WANDB_MODE": "disabled",
        "OMP_NUM_THREADS": "1",
    }
    return Chain(command, environment, root, _launch(command, environment, root), root / "logs" / "smoke")


def test_a_paper_member_trains_validates_and_saves_every_epoch(chain):
    """The member's arguments have to be ones upstream's training loop runs with, not only ones its parser accepts."""
    run_dir = chain.run_dir

    assert chain.training.returncode == 0, chain.training.stderr[-4000:]
    results = [
        json.loads(line) for line in (run_dir / "checkpoints" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [line["epoch"] for line in results] == [1, 2]
    for line in results:
        assert set(line) == {"clip_val_loss", "val_precision", "val_recall", "val_f1", "epoch", "num_samples"}
        assert line["num_samples"] == SPLIT_SIZES["validation"], "every validation image is scored, the last partial batch too"
        assert 0.0 <= line["val_f1"] <= 1.0
    assert sorted(path.name for path in (run_dir / "checkpoints").glob("epoch_*.pt")) == ["epoch_1.pt", "epoch_2.pt"]


def test_the_run_records_the_recipe_it_was_launched_with(chain):
    """params.txt is what the export reads, and the only record of a run: the pinned recipe has to be in it."""
    params = export.read_params(chain.run_dir)

    assert (params["lr"], params["wd"], params["lr_scheduler"]) == ("0.0001", "0.2", "cosine")
    assert (params["beta1"], params["beta2"], params["eps"]) == ("0.9", "0.98", "1e-06")
    assert params["image_mean"] == "[0.48145466, 0.4578275, 0.40821073]"
    assert (params["train_num_samples"], params["val_num_samples"]) == ("32", "12")
    assert (params["local_loss"], params["gather_with_grad"], params["aug_cfg"]) == ("True", "True", "{}")


def test_a_second_launch_of_the_same_run_fails_instead_of_passing_for_a_training(chain):
    """Upstream prints "Experiment already exists" and returns: with status 0, a job that trained nothing looks done."""
    checkpoints = chain.run_dir / "checkpoints"
    saved = {path.name: path.stat().st_mtime_ns for path in checkpoints.iterdir()}

    again = _launch(chain.command, chain.environment, chain.directory)

    assert again.returncode == 1
    assert "Experiment already exists" in again.stdout + again.stderr
    assert {path.name: path.stat().st_mtime_ns for path in checkpoints.iterdir()} == saved


def test_the_selected_epoch_is_the_one_with_the_highest_validation_f1(chain, capsys):
    """The selection has to read what this very training wrote, where it wrote it."""
    run_dir = chain.run_dir
    scores = [json.loads(line) for line in (run_dir / "checkpoints" / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    best = min(scores, key=lambda line: (-line["val_f1"], line["epoch"]))["epoch"]

    status = select.main([str(run_dir)])

    assert status == 0
    assert f"smoke: epoch {best} is selected" in capsys.readouterr().out
    assert select.select_best_checkpoint(run_dir).checkpoint == run_dir / "checkpoints" / f"epoch_{best}.pt"


def test_the_exported_folder_is_the_selected_checkpoint(chain, tmp_path):
    """What is released is the folder: it has to load in open_clip with the very tensors training saved."""
    run_dir = chain.run_dir
    selected = select.select_best_checkpoint(run_dir)
    out = tmp_path / "CLIP-tiny.planktonzilla-pt"

    status = export.main([str(run_dir), "--out", str(out), "--no-tokenizer-files"])

    assert status == 0
    trained = torch.load(selected.checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    model, _, preprocess = open_clip.create_model_and_transforms(f"local-dir:{out}")
    exported = model.state_dict()
    assert exported.keys() == trained.keys()
    assert all(torch.equal(exported[name], trained[name]) for name in trained)
    assert list(preprocess.transforms[-1].mean) == [0.48145466, 0.4578275, 0.40821073]
    assert json.loads((out / "export_info.json").read_text(encoding="utf-8"))["epoch"] == selected.epoch
