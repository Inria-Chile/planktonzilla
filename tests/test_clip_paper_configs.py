"""
(c) Inria

Tests for the configurations of the paper's four contrastive CLIP fine-tunings, and for what the
Hydra front-end does for them.

``configs/clip_pretrain/paper*.yaml`` are the record of the recipe of Table 5 (arXiv:2606.00080):
these tests pin what each member hands upstream's own parser, value by value. They also pin what
the front-end adds so that a member is one command: the shards are read off a directory; a launch
is refused that would not train with the paper's global batch, that would start a model of the
Hub from random weights for want of its weights file, or that logs to a TensorBoard which is not
installed; and a refusal of upstream's is a failing exit status. Nothing here loads a model, reads
a shard or asks the Hub for anything: the Hugging Face cache is a directory of the test.
"""

import importlib.machinery
import importlib.util
import json
from pathlib import Path

import httpx2
import huggingface_hub.constants
import open_clip
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from open_clip_train.params import get_default_params

from planktonzilla.clip_train import hydra_main
from planktonzilla.clip_train.hydra_main import (
    CONFIG_DIR,
    CONFIG_NAME,
    build_argv,
    check_global_batch_size,
    check_starting_weights,
    find_shards,
    render_argv,
    resolve_shards,
    validate_argv,
)

OPENAI_MEAN = [0.48145466, 0.4578275, 0.40821073]
OPENAI_STD = [0.26862954, 0.26130258, 0.27577711]

# What differs between the four runs: the starting weights, the name of the released model, and
# the two Adam settings upstream derives from the spelling of the model name.
MEMBERS = {
    "paper_vit_b16_openai": {
        "model": "ViT-B-16",
        "pretrained": "openai",
        "name": "CLIP-ViT-B-16.openai-pt.planktonzilla-pt",
        "beta2": 0.98,
        "eps": 1e-6,
    },
    "paper_vit_b16_bioclip": {
        "model": "hf-hub:imageomics/bioclip",
        "pretrained": "",
        "name": "CLIP-ViT-B-16.bioclip-pt.planktonzilla-pt",
        "beta2": 0.999,
        "eps": 1e-8,
    },
    "paper_vit_l14_laion2b": {
        "model": "ViT-L-14",
        "pretrained": "laion2b_s32b_b82k",
        "name": "CLIP-ViT-L-14.laion2b-pt.planktonzilla-pt",
        "beta2": 0.98,
        "eps": 1e-6,
    },
    "paper_vit_l14_bioclip2": {
        "model": "hf-hub:imageomics/bioclip-2",
        "pretrained": "",
        "name": "CLIP-ViT-L-14.bioclip2-pt.planktonzilla-pt",
        "beta2": 0.999,
        "eps": 1e-8,
    },
}

# Table 5 of the paper.
TABLE_5 = {
    "lr": 1e-4,
    "wd": 0.2,
    "warmup": 1000,
    "lr_scheduler": "cosine",
    "epochs": 100,
    "batch_size": 256,
    "accum_freq": 1,
}
# What the paper does not state and the configurations pin all the same.
PINNED = {
    "opt": "adamw",
    "beta1": 0.9,
    "precision": "amp",
    "seed": 0,
    "workers": 4,
    "local_loss": True,
    "gather_with_grad": True,
    "grad_checkpointing": True,
    "force_quick_gelu": False,
    "aug_cfg": {},
    "image_mean": OPENAI_MEAN,
    "image_std": OPENAI_STD,
    "image_interpolation": "bicubic",
    "image_resize_mode": "shortest",
    "val_frequency": 1,
    "save_frequency": 5,
    "dataset_type": "webdataset",
    "resume": None,
}
WORLD_SIZE_VARIABLES = ("WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE")
# The two members whose architecture and starting weights are those of a Hub repo, and the repo.
HUB_MEMBERS = {
    member: run["model"].removeprefix("hf-hub:") for member, run in MEMBERS.items() if run["model"].startswith("hf-hub:")
}
# The two files upstream loads the weights of a Hub repo from, in the order it asks for them.
HUB_WEIGHTS = ("open_clip_model.safetensors", "open_clip_pytorch_model.bin")
# The commit a cache of the tests says `main` is at.
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _compose(*overrides):
    with initialize_config_dir(version_base="1.3", config_dir=CONFIG_DIR, job_name="test_clip_paper_configs"):
        return compose(config_name=CONFIG_NAME, overrides=list(overrides))


def _write_export(root, shards=None, sizes=True):
    """Lay out an export of shards as ``pz_paper export-clip`` does: empty shards, 1,000 samples each."""
    for split, count in (shards or {"train": 3, "validation": 2}).items():
        directory = root / split
        directory.mkdir(parents=True)
        names = [f"shard_{index:05d}.tar" for index in range(count)]
        for name in names:
            (directory / name).touch()
        if sizes:
            (directory / "sizes.json").write_text(json.dumps(dict.fromkeys(names, 1000)), encoding="utf-8")
    return root


def _upstream_args(*overrides):
    """What upstream's parser makes of a composed configuration, the shards resolved."""
    cfg = _compose(*overrides)
    resolve_shards(cfg)
    return validate_argv(build_argv(cfg))


@pytest.fixture()
def export(tmp_path):
    """A complete export: three training shards and two validation shards, with their counts."""
    return _write_export(tmp_path / "clip")


@pytest.fixture()
def one_process(monkeypatch):
    """No launcher around: upstream then counts one process."""
    for variable in WORLD_SIZE_VARIABLES:
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture()
def clip_main_calls(monkeypatch):
    """Replace the launch of upstream by a recorder whose return value a test can set."""
    calls = {"argv": [], "result": None}

    def fake_clip_main(argv):
        calls["argv"].append(argv)
        return calls["result"]

    monkeypatch.setattr("planktonzilla.clip_train.main.main", fake_clip_main)
    return calls


def _cache_repo(cache, repo_id, files):
    """Put empty ``files`` of a model repo in a Hugging Face cache, laid out as the client does.

    Returns:
        The directory of the files: the snapshot of the commit ``main`` points at.
    """
    repo = cache / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo / "snapshots" / COMMIT
    snapshot.mkdir(parents=True, exist_ok=True)
    (repo / "refs").mkdir(exist_ok=True)
    (repo / "refs" / "main").write_text(COMMIT, encoding="utf-8")
    for name in files:
        (snapshot / name).touch()
    return snapshot


@pytest.fixture()
def hub_cache(tmp_path, monkeypatch):
    """An empty Hugging Face cache of the test's own, and the Hub switched off as the launcher does (HF_HUB_OFFLINE=1).

    Returns:
        The directory of the cache, the client's default for the length of the test.
    """
    cache = tmp_path / "hub-cache"
    cache.mkdir()
    # The client reads the two variables when it is imported, and these two constants at every call.
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    return cache


def _tensorboard(monkeypatch, installed):
    """Make the tensorboard package look installed, or not, whatever the environment of the tests holds."""
    find_spec = importlib.util.find_spec

    def find_spec_of(name, package=None):
        if name != "tensorboard":
            return find_spec(name, package)
        return importlib.machinery.ModuleSpec("tensorboard", None) if installed else None

    monkeypatch.setattr(importlib.util, "find_spec", find_spec_of)


# --------------------------------------------------------------------------------------
# The four members
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("member", MEMBERS)
def test_each_paper_member_hands_upstream_the_recipe_of_the_paper(member, export):
    """A member that lost or changed a value of Table 5 would train another model under the paper's name."""
    args = _upstream_args(f"clip_pretrain={member}", f"shards_dir={export}")

    for key, value in {**TABLE_5, **PINNED, **MEMBERS[member]}.items():
        expected = pytest.approx(value) if isinstance(value, float) else value
        assert getattr(args, key) == expected, f"{member}: {key}"


@pytest.mark.parametrize("member", MEMBERS)
def test_each_paper_member_fixes_the_global_batch_of_the_paper(member):
    """Table 5 gives the batch over all GPUs; a member without it lets any allocation train."""
    assert _compose(f"clip_pretrain={member}").global_batch_size == 16384


@pytest.mark.parametrize("member", MEMBERS)
def test_the_adam_settings_of_a_member_are_those_upstream_derives_from_its_model_name(member):
    """The pins must be what the authors' launcher got by passing neither, or the optimizer differs from theirs."""
    derived = get_default_params(MEMBERS[member]["model"])

    assert MEMBERS[member]["beta2"] == derived["beta2"]
    assert MEMBERS[member]["eps"] == derived["eps"]


@pytest.mark.parametrize("member", [name for name, run in MEMBERS.items() if run["pretrained"]])
def test_the_pretrained_tag_of_a_member_exists_in_the_installed_open_clip(member):
    """A tag upstream does not know fails after the model is built, on every rank of a scheduled job."""
    assert (MEMBERS[member]["model"], MEMBERS[member]["pretrained"]) in open_clip.list_pretrained()


def test_the_laion_weights_come_with_other_statistics_than_the_ones_pinned():
    """Dropping the pin from the LAION-2B member would silently train it with mean = std = 0.5."""
    own = open_clip.get_pretrained_cfg("ViT-L-14", "laion2b_s32b_b82k")

    assert list(own["mean"]) == [0.5, 0.5, 0.5]
    assert list(own["std"]) == [0.5, 0.5, 0.5]


def test_the_openai_weights_are_quick_gelu_and_the_member_does_not_force_it(export):
    """The released model is a GELU model: forcing QuickGELU would train an architecture its config does not declare."""
    assert open_clip.get_pretrained_cfg("ViT-B-16", "openai")["quick_gelu"] is True
    assert _upstream_args("clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}").force_quick_gelu is False


@pytest.mark.parametrize("architecture", ["ViT-B-16", "ViT-L-14"])
def test_the_input_size_of_table_5_is_the_architectures_own(architecture):
    """No member sets the input size: 224 x 224 has to be what the architecture brings."""
    assert open_clip.get_model_config(architecture)["vision_cfg"]["image_size"] == 224


def test_the_shared_recipe_alone_is_not_a_run(export):
    """`clip_pretrain=paper` must fail on its missing model, not train some default one."""
    cfg = _compose("clip_pretrain=paper", f"shards_dir={export}")
    resolve_shards(cfg)

    with pytest.raises(ValueError, match="model"):
        build_argv(cfg)


def test_the_starting_weights_of_a_member_can_be_overridden_without_a_plus(export):
    """A key the recipe does not declare needs `+` on the command line, which nobody guesses."""
    args = _upstream_args(
        "clip_pretrain=paper_vit_b16_openai", "clip_pretrain.pretrained=laion2b_s34b_b88k", f"shards_dir={export}"
    )

    assert args.pretrained == "laion2b_s34b_b88k"


def test_the_statistics_of_a_member_can_be_overridden_from_the_command_line(export):
    """The LAION-2B member documents this override; a list that reached upstream as one string would be refused."""
    args = _upstream_args(
        "clip_pretrain=paper_vit_l14_laion2b",
        "clip_pretrain.image_mean=[0.5,0.5,0.5]",
        "clip_pretrain.image_std=[0.5,0.5,0.5]",
        f"shards_dir={export}",
    )

    assert args.image_mean == [0.5, 0.5, 0.5]
    assert args.image_std == [0.5, 0.5, 0.5]


def test_the_augmentation_of_a_member_can_be_switched_on_from_the_command_line(export):
    """The recipe documents this override; a mapping that reached upstream as one string would be refused."""
    args = _upstream_args(
        "clip_pretrain=paper_vit_b16_openai", "clip_pretrain.aug_cfg={trivial_augment:true}", f"shards_dir={export}"
    )

    assert args.aug_cfg == {"trivial_augment": True}


def test_an_interrupted_run_of_a_member_can_be_continued_from_the_command_line(export):
    """A 100-epoch job outlives its time limit: the documented override has to reach upstream as --resume latest."""
    args = _upstream_args("clip_pretrain=paper_vit_b16_openai", "clip_pretrain.resume=latest", f"shards_dir={export}")

    assert args.resume == "latest"


def test_the_default_member_is_not_given_the_paper_guards():
    """The EVA02 default must keep launching as before: no shard directory, no batch to match."""
    cfg = _compose()

    assert cfg.clip_pretrain.model == "EVA02-L-14"
    assert cfg.shards_dir is None
    assert cfg.global_batch_size is None
    assert cfg.dry_run is False


# --------------------------------------------------------------------------------------
# Rendering lists and mappings
# --------------------------------------------------------------------------------------


def test_a_list_becomes_one_argument_per_element():
    """Upstream's nargs flags take separate arguments; "[0.5, 0.5, 0.5]" as one of them is not a float."""
    argv = render_argv(OmegaConf.create({"image_mean": [0.5, 0.25, 0.125]}))

    assert argv == ["--image-mean", "0.5", "0.25", "0.125"]


def test_a_mapping_becomes_key_value_arguments():
    """Upstream's --aug-cfg takes key=value arguments; a Python dict as one of them cannot be split."""
    argv = render_argv(OmegaConf.create({"aug_cfg": {"trivial_augment": True, "scale": [0.8, 1.0]}}))

    assert argv == ["--aug-cfg", "trivial_augment=True", "scale=[0.8, 1.0]"]
    assert validate_argv([*argv, "--train-data", "x"]).aug_cfg == {"trivial_augment": True, "scale": [0.8, 1.0]}


# --------------------------------------------------------------------------------------
# shards_dir
# --------------------------------------------------------------------------------------


def test_the_paper_members_read_the_directory_the_exporter_writes_by_default(monkeypatch):
    """The two defaults have to meet, or `pz_paper export-clip` then `pz_train_clip` finds no shard."""
    from planktonzilla.paper.experiment_data import DEFAULT_CLIP_DIR

    monkeypatch.delenv("PZ_PAPER_ROOT", raising=False)

    cfg = _compose("clip_pretrain=paper_vit_b16_openai")

    assert Path(cfg.shards_dir).relative_to(cfg.paths.root_dir) == DEFAULT_CLIP_DIR


def test_the_paper_members_follow_the_exporter_to_another_root(monkeypatch, tmp_path):
    """On a cluster the shards go to a scratch file system through PZ_PAPER_ROOT: the run must look there too."""
    from planktonzilla.paper.cli import Layout

    monkeypatch.setenv("PZ_PAPER_ROOT", str(tmp_path / "scratch"))

    cfg = _compose("clip_pretrain=paper_vit_b16_openai")

    assert Path(cfg.shards_dir) == Layout().clip == tmp_path / "scratch" / "clip"


def test_a_root_set_to_nothing_is_no_root_for_the_run_as_for_the_exporter(monkeypatch):
    """`export PZ_PAPER_ROOT=` in a job script: the exporter then writes under data/paper, and the run must look there."""
    from planktonzilla.paper.cli import Layout

    monkeypatch.setenv("PZ_PAPER_ROOT", "")

    cfg = _compose("clip_pretrain=paper_vit_b16_openai")

    assert Path(cfg.shards_dir) == Layout().clip.resolve()
    assert Path(cfg.shards_dir).name == "clip" and Path(cfg.shards_dir).parent.name == "paper"


def test_the_shard_patterns_and_the_sample_counts_come_from_the_directory(export):
    """A pattern written by hand goes stale with the export: one shard short trains on less without a word."""
    args = _upstream_args("clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}")

    assert args.train_data == str(export / "train" / "shard_{00000..00002}.tar")
    assert args.val_data == str(export / "validation" / "shard_{00000..00001}.tar")
    assert args.train_num_samples == 3000
    assert args.val_num_samples == 2000


def test_the_front_end_keys_are_not_passed_on_to_upstream(export):
    """shards_dir, global_batch_size and dry_run are no upstream flags: rendered, they would stop every launch."""
    cfg = _compose("clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}")
    resolve_shards(cfg)

    assert not {"--shards-dir", "--global-batch-size", "--dry-run"} & set(build_argv(cfg))


def test_a_single_shard_is_named_by_its_file(tmp_path):
    """A split of one shard must still be found by upstream, which expands the pattern itself."""
    export = _write_export(tmp_path / "clip", shards={"train": 1})

    assert find_shards(export / "train") == (str(export / "train" / "shard_00000.tar"), 1000)


@pytest.mark.parametrize("shards", [3, 1], ids=["three shards", "one shard"])
@pytest.mark.parametrize(
    "name", ["{a,b}", "{1..3}", "run{", "}", "back\\slash", "\\{a,b\\}\\", "a b,c=d", 'it\'s "here"', "$HOME ~ *"]
)
def test_the_pattern_of_a_directory_with_braces_or_backslashes_names_its_shards(tmp_path, name, shards):
    """Upstream expands the braces of the whole pattern, the directory's too: unescaped they name other files, or none."""
    shardlists = pytest.importorskip("webdataset.shardlists")
    from planktonzilla.paper import experiment_data

    directory = _write_export(tmp_path / name, shards={"train": shards}) / "train"

    pattern, samples = find_shards(directory)

    assert shardlists.expand_urls(pattern) == [f"{directory}/shard_{index:05d}.tar" for index in range(shards)]
    assert samples == 1000 * shards
    if shards > 1:  # the pattern an export records for the same directory
        assert pattern == experiment_data.shard_pattern(directory, shards)


def test_shards_under_a_path_no_pattern_can_name_are_refused(tmp_path):
    """Upstream cuts a pattern at every «::», whatever stands before it: the run would look for two directories."""
    directory = _write_export(tmp_path / "a::b", shards={"train": 3}) / "train"

    with pytest.raises(ValueError, match="open_clip reads «::» in a shard pattern as the border between two patterns"):
        find_shards(directory)


def test_patterns_given_explicitly_win_over_the_directory(tmp_path):
    """Someone who names the shards must get those, whatever the default directory holds or lacks."""
    args = _upstream_args(
        "clip_pretrain=paper_vit_b16_openai",
        "clip_pretrain.train_data='/elsewhere/train/shard_{00000..00009}.tar'",
        "clip_pretrain.val_data='/elsewhere/val/shard_{00000..00001}.tar'",
        f"shards_dir={tmp_path / 'not there'}",
    )

    assert args.train_data == "/elsewhere/train/shard_{00000..00009}.tar"
    assert args.val_data == "/elsewhere/val/shard_{00000..00001}.tar"
    assert args.train_num_samples is None


def test_the_default_member_can_be_pointed_at_a_directory_too(export):
    """shards_dir belongs to the front-end, not to the paper members: it has to fill a group that lacks the keys."""
    args = _upstream_args(f"shards_dir={export}")

    assert args.model == "EVA02-L-14"
    assert args.train_data == str(export / "train" / "shard_{00000..00002}.tar")
    assert args.val_num_samples == 2000


def test_a_missing_validation_directory_is_reported_under_the_name_it_must_have(tmp_path):
    """The authors' launcher read `val/`, which no exporter writes; the error has to name the right directory."""
    export = _write_export(tmp_path / "clip", shards={"train": 2})
    (export / "val").mkdir()

    with pytest.raises(FileNotFoundError, match="validation"):
        resolve_shards(_compose("clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}"))


def test_an_export_with_a_shard_missing_is_refused(export):
    """Upstream skips a shard it cannot open: a gap would train on a part of the split without a word."""
    (export / "train" / "shard_00001.tar").unlink()

    with pytest.raises(ValueError, match=r"shard_00001\.tar"):
        find_shards(export / "train")


def test_an_export_whose_counts_list_other_shards_is_refused(export):
    """Counts that are not those of the shards on disk are those of another export, or of one cut short."""
    (export / "train" / "shard_00003.tar").touch()

    with pytest.raises(ValueError, match="did not finish"):
        find_shards(export / "train")


@pytest.mark.parametrize(("split", "key"), [("train", "train_num_samples"), ("validation", "val_num_samples")])
def test_shards_without_their_counts_ask_for_the_number_of_samples(tmp_path, split, key):
    """Without the count an interrupted export passes for a complete one; the error has to name the key to give."""
    export = _write_export(tmp_path / "clip")
    (export / split / "sizes.json").unlink()

    with pytest.raises(ValueError, match=f"clip_pretrain.{key}"):
        resolve_shards(_compose("clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}"))


def test_an_export_of_the_older_script_works_once_given_its_counts(tmp_path):
    """save_planktonzilla_for_clip.py writes no counts: its exports must stay usable."""
    export = _write_export(tmp_path / "clip", sizes=False)

    args = _upstream_args(
        "clip_pretrain=paper_vit_b16_openai",
        f"shards_dir={export}",
        "clip_pretrain.train_num_samples=2500",
        "clip_pretrain.val_num_samples=1200",
    )

    assert args.train_data == str(export / "train" / "shard_{00000..00002}.tar")
    assert (args.train_num_samples, args.val_num_samples) == (2500, 1200)


# --------------------------------------------------------------------------------------
# The global batch
# --------------------------------------------------------------------------------------


def test_the_allocation_of_the_paper_passes_the_global_batch_check(monkeypatch, export):
    """64 processes of 256 images are the paper's launch: refusing it would refuse the reproduction."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    args = _upstream_args("clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}")

    assert check_global_batch_size(16384, args) == 16384


def test_a_launch_on_fewer_gpus_is_refused_with_the_batch_size_to_use(monkeypatch, export):
    """The same command on 8 GPUs would train with an eighth of the batch; the message has to say what to pass."""
    monkeypatch.setenv("WORLD_SIZE", "8")
    args = _upstream_args("clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}")

    with pytest.raises(ValueError) as refusal:
        check_global_batch_size(16384, args)

    assert "2,048" in str(refusal.value), "the batch the launch would have"
    assert "clip_pretrain.batch_size=2048 clip_pretrain.accum_freq=1" in str(refusal.value)
    assert "clip_pretrain.batch_size=256 clip_pretrain.accum_freq=8" in str(refusal.value)


def test_accumulation_makes_up_for_fewer_gpus(monkeypatch, export):
    """8 GPUs x 512 x 4 accumulated batches is the paper's batch: the check must count the accumulation."""
    monkeypatch.setenv("WORLD_SIZE", "8")
    args = _upstream_args(
        "clip_pretrain=paper_vit_b16_openai",
        "clip_pretrain.batch_size=512",
        "clip_pretrain.accum_freq=4",
        f"shards_dir={export}",
    )

    assert check_global_batch_size(16384, args) == 16384


def test_a_number_of_processes_that_does_not_divide_the_batch_is_told_so(monkeypatch, export):
    """On 48 GPUs no batch size gives 16,384: suggesting 341 would start a job that is refused again."""
    monkeypatch.setenv("WORLD_SIZE", "48")
    args = _upstream_args("clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}")

    with pytest.raises(ValueError, match="has to divide") as refusal:
        check_global_batch_size(16384, args)

    assert "clip_pretrain.batch_size=" not in str(refusal.value)


def test_a_configuration_without_a_global_batch_is_not_checked(one_process, export):
    """The default member fixes no batch: it must launch on any allocation, as before."""
    args = _upstream_args(f"shards_dir={export}")

    assert check_global_batch_size(None, args) == 256


@pytest.mark.parametrize("variable", ["PMI_SIZE", "OMPI_COMM_WORLD_SIZE"])
def test_the_size_of_an_mpi_launch_is_not_a_number_of_processes_that_train_together(one_process, monkeypatch, export, variable):
    """Under mpirun upstream starts each process as a run of one: counted as 8, 8 x 2,048 passes for the paper's batch."""
    monkeypatch.setenv(variable, "8")
    args = _upstream_args("clip_pretrain=paper_vit_b16_openai", "clip_pretrain.batch_size=2048", f"shards_dir={export}")

    with pytest.raises(ValueError, match=r"a global batch of 2,048 \(1 process\(es\) x batch_size 2048 "):
        check_global_batch_size(16384, args)


@pytest.mark.parametrize(
    ("variable", "extra"),
    [
        # The tasks of an srun step, without torchrun.
        ("SLURM_NTASKS", []),
        # With upstream's --horovod the processes of an MPI launch do train together.
        ("OMPI_COMM_WORLD_SIZE", ["+clip_pretrain.horovod=true"]),
    ],
)
def test_the_processes_upstream_trains_over_are_counted_however_they_were_started(
    one_process, monkeypatch, export, variable, extra
):
    """torchrun is not the only launch upstream trains distributed under: refusing the others would refuse a right batch."""
    monkeypatch.setenv(variable, "8")
    args = _upstream_args("clip_pretrain=paper_vit_b16_openai", "clip_pretrain.batch_size=2048", f"shards_dir={export}", *extra)

    assert check_global_batch_size(16384, args) == 16384


# --------------------------------------------------------------------------------------
# The launch
# --------------------------------------------------------------------------------------


def test_a_launch_that_misses_the_global_batch_never_reaches_upstream(one_process, clip_main_calls, export, capsys):
    """The refusal has to come before upstream is called, or the wrong recipe has already started training."""
    status = hydra_main.main(["clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}"])

    assert status == 2
    assert clip_main_calls["argv"] == []
    output = capsys.readouterr()
    assert output.err.startswith("error: This launch would train with a global batch of 256 ")
    assert "clip_pretrain.batch_size=16384 clip_pretrain.accum_freq=1" in output.err
    assert output.out == ""


def test_a_launch_before_the_export_stops_on_where_the_shards_are_expected(one_process, clip_main_calls, tmp_path, capsys):
    """A first launch has no shards yet: a traceback would bury that one command of the chain is missing."""
    status = hydra_main.main(["clip_pretrain=paper_vit_b16_openai", f"shards_dir={tmp_path / 'clip'}"])

    assert status == 2
    assert clip_main_calls["argv"] == []
    output = capsys.readouterr()
    assert output.err.startswith(f"error: {tmp_path / 'clip' / 'train'} does not exist.")
    assert "pz_paper export-clip" in output.err


@pytest.mark.parametrize("dry_run", ["false", "true"])
def test_an_export_that_did_not_finish_stops_the_launch_with_its_reason(one_process, clip_main_calls, export, capsys, dry_run):
    """A job that trains on a part of the split looks like any other: it must end here, on a status and a line."""
    (export / "validation" / "shard_00000.tar").unlink()

    status = hydra_main.main(["clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}", f"dry_run={dry_run}"])

    assert status == 2
    assert clip_main_calls["argv"] == []
    output = capsys.readouterr()
    assert output.err.startswith("error: ")
    assert "shard_00000.tar" in output.err
    assert output.out == ""


def test_a_launch_with_the_global_batch_reaches_upstream(monkeypatch, clip_main_calls, hub_cache, export):
    """The guard must let the paper's own launch through, with the arguments of its member."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    # The member starts from a Hub repo: its weights are where the launch looks for them.
    _cache_repo(hub_cache, "imageomics/bioclip-2", ["open_clip_config.json", "open_clip_model.safetensors"])

    status = hydra_main.main(["clip_pretrain=paper_vit_l14_bioclip2", f"shards_dir={export}"])

    assert status == 0
    (argv,) = clip_main_calls["argv"]
    assert argv[argv.index("--model") + 1] == "hf-hub:imageomics/bioclip-2"
    assert argv[argv.index("--name") + 1] == "CLIP-ViT-L-14.bioclip2-pt.planktonzilla-pt"


def test_a_run_upstream_refuses_to_start_is_a_failing_status(monkeypatch, clip_main_calls, export):
    """Upstream prints "Experiment already exists" and returns -1: reported as success, the job looks trained."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    clip_main_calls["result"] = -1

    assert hydra_main.main(["clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}"]) == 1


def test_a_dry_run_prints_the_command_and_launches_nothing(monkeypatch, clip_main_calls, export, capsys):
    """dry_run is how a launch is checked from a login node: it must show the command and start no training."""
    monkeypatch.setenv("WORLD_SIZE", "64")

    status = hydra_main.main(["clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}", "dry_run=true"])

    printed = capsys.readouterr().out
    assert status == 0
    assert clip_main_calls["argv"] == []
    assert printed.startswith("python -m planktonzilla.clip_train.main --model ViT-B-16 --pretrained openai ")
    # Quoted, so that pasting the line does not let the shell expand the braces.
    assert f"--train-data '{export}/train/shard_{{00000..00002}}.tar'" in printed
    assert "Global batch: 16,384." in printed


def test_a_dry_run_reports_a_global_batch_that_would_be_refused(one_process, clip_main_calls, export, capsys):
    """On a login node there is one process: the dry run has to show the command anyway, and say what is missing."""
    status = hydra_main.main(["clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}", "dry_run=true"])

    printed = capsys.readouterr().out
    assert status == 0
    assert clip_main_calls["argv"] == []
    assert "python -m planktonzilla.clip_train.main" in printed
    assert "Not launched as it is" in printed
    assert "clip_pretrain.batch_size=256 clip_pretrain.accum_freq=64" in printed


# --------------------------------------------------------------------------------------
# The starting weights of a model named by a Hub repo
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("member", HUB_MEMBERS)
def test_a_hub_member_whose_weights_cannot_be_read_never_reaches_upstream(
    monkeypatch, clip_main_calls, hub_cache, export, capsys, member
):
    """open_clip only warns when the weights file is not to be had, and trains from random weights under the paper's name."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    # What a download cut short leaves: the small config, and no weights.
    _cache_repo(hub_cache, HUB_MEMBERS[member], ["open_clip_config.json"])

    status = hydra_main.main([f"clip_pretrain={member}", f"shards_dir={export}"])

    assert status == 2
    assert clip_main_calls["argv"] == []
    output = capsys.readouterr()
    assert output.err.startswith(f"error: The starting weights of hf-hub:{HUB_MEMBERS[member]} cannot be read (")
    assert "random weights" in output.err
    assert "HF_HUB_OFFLINE=1" in output.err
    assert f"the Hugging Face cache ({hub_cache})" in output.err, "the cache the job read, which may not be the login node's"
    assert output.err.count("\n") == 1, "one line a process, as for every refusal"
    assert output.out == ""


def test_a_hub_model_is_told_by_the_prefix_upstream_gives_it():
    """The front-end restates the prefix, to keep open_clip out of a dry run: under another one the check would be skipped."""
    assert hydra_main.HUB_MODEL_PREFIX == open_clip.factory.HF_HUB_PREFIX


def test_the_refusal_does_not_carry_a_token_the_client_quotes(monkeypatch, clip_main_calls, export, capsys):
    """Online, a token saved with a stray character is refused as a header and quoted in the error: 64 processes print it."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    made_up = "hf_" + "MadeUpForThisTestOnly" * 2

    def refused_header(model_id, **options):
        # As upstream does: its own error, raised while it handles the client's and quoting it.
        try:
            raise httpx2.LocalProtocolError(f"Illegal header value {('Bearer ' + made_up + chr(12)).encode()!r}")
        except Exception as error:
            raise FileNotFoundError(
                f"Failed to download file (open_clip_pytorch_model.bin) for {model_id}. Last error: {error}"
            )

    monkeypatch.setattr("open_clip.pretrained.download_pretrained_from_hf", refused_header)
    launch = ["clip_pretrain=paper_vit_b16_bioclip", f"shards_dir={export}"]

    status = hydra_main.main(launch)
    with pytest.raises(FileNotFoundError) as refusal:
        check_starting_weights(_upstream_args(*launch))

    assert status == 2
    assert clip_main_calls["argv"] == []
    assert made_up not in capsys.readouterr().err
    assert made_up not in str(refusal.value) and "check HF_TOKEN" in str(refusal.value)
    # A traceback prints what an error was raised from, in its own words.
    assert refusal.value.__cause__ is None and refusal.value.__suppress_context__


def test_an_error_that_quotes_no_credential_stays_the_cause_of_the_refusal(hub_cache, export):
    """What the client said in full is what tells a cache that is elsewhere from a repo that does not exist."""
    with pytest.raises(FileNotFoundError) as refusal:
        check_starting_weights(_upstream_args("clip_pretrain=paper_vit_b16_bioclip", f"shards_dir={export}"))

    assert isinstance(refusal.value.__cause__, FileNotFoundError)
    assert "open_clip_pytorch_model.bin" in str(refusal.value.__cause__)


@pytest.mark.parametrize("weights", HUB_WEIGHTS)
def test_a_hub_member_is_launched_once_its_weights_are_in_the_cache(monkeypatch, clip_main_calls, hub_cache, export, weights):
    """Offline the cache is all there is: either of the two files upstream loads has to let the launch through."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    _cache_repo(hub_cache, "imageomics/bioclip", ["open_clip_config.json", weights])

    status = hydra_main.main(["clip_pretrain=paper_vit_b16_bioclip", f"shards_dir={export}"])

    assert status == 0
    assert len(clip_main_calls["argv"]) == 1


def test_the_weights_are_looked_for_in_the_cache_the_run_is_given(monkeypatch, clip_main_calls, hub_cache, export, tmp_path):
    """Upstream's --cache-dir moves the cache of a run: weights that are in the default one are not those it will load."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    _cache_repo(hub_cache, "imageomics/bioclip", ["open_clip_config.json", *HUB_WEIGHTS])
    other = tmp_path / "cache of the run"
    launch = ["clip_pretrain=paper_vit_b16_bioclip", f"shards_dir={export}", f"+clip_pretrain.cache_dir='{other}'"]

    refused = hydra_main.main(launch)
    _cache_repo(other, "imageomics/bioclip", HUB_WEIGHTS[:1])
    accepted = hydra_main.main(launch)

    assert (refused, accepted) == (2, 0)


def test_a_launch_from_a_named_checkpoint_does_not_need_the_starting_weights(
    monkeypatch, clip_main_calls, hub_cache, export, tmp_path
):
    """A checkpoint replaces every weight of the model: the launch must not be refused for weights it will not use."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    _cache_repo(hub_cache, "imageomics/bioclip", ["open_clip_config.json"])

    status = hydra_main.main(
        ["clip_pretrain=paper_vit_b16_bioclip", f"shards_dir={export}", f"clip_pretrain.resume={tmp_path / 'epoch_5.pt'}"]
    )

    assert status == 0
    assert len(clip_main_calls["argv"]) == 1


@pytest.mark.parametrize(
    ("saved", "extra", "status"),
    [
        # The first launch of a run: `latest` finds nothing and upstream starts from the starting weights.
        ([], [], 2),
        (["epoch_5.pt"], [], 0),
        # With --save-most-recent upstream continues from epoch_latest.pt, or starts afresh.
        (["epoch_5.pt"], ["+clip_pretrain.save_most_recent=true"], 2),
        (["epoch_5.pt", "epoch_latest.pt"], ["+clip_pretrain.save_most_recent=true"], 0),
        # With --remote-sync upstream looks in the remote store, which is not asked here: what is on this disk says nothing.
        (["epoch_5.pt"], ["+clip_pretrain.remote_sync=s3://a-bucket/runs"], 2),
    ],
)
def test_resume_latest_needs_the_starting_weights_until_the_run_has_a_checkpoint(
    monkeypatch, clip_main_calls, hub_cache, export, tmp_path, saved, extra, status
):
    """A job always submitted with resume=latest starts from the starting weights once: `latest` is not yet a checkpoint."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    _cache_repo(hub_cache, "imageomics/bioclip", ["open_clip_config.json"])
    checkpoints = tmp_path / "logs" / MEMBERS["paper_vit_b16_bioclip"]["name"] / "checkpoints"
    checkpoints.mkdir(parents=True)
    for name in saved:
        (checkpoints / name).touch()

    launched = hydra_main.main(
        [
            "clip_pretrain=paper_vit_b16_bioclip",
            f"shards_dir={export}",
            "clip_pretrain.resume=latest",
            f"paths.log_dir={tmp_path / 'logs'}",
            *extra,
        ]
    )

    assert launched == status
    assert len(clip_main_calls["argv"]) == (1 if status == 0 else 0)


def test_resume_latest_of_a_run_without_a_name_needs_the_starting_weights(one_process, clip_main_calls, hub_cache, export):
    """Upstream gives a run without a name a new, dated one: there is no directory to look in, and nothing to continue."""
    _cache_repo(hub_cache, "imageomics/bioclip", ["open_clip_config.json"])

    # The default member, which names no run.
    status = hydra_main.main(
        [f"shards_dir={export}", "clip_pretrain.model=hf-hub:imageomics/bioclip", "+clip_pretrain.resume=latest"]
    )

    assert status == 2
    assert clip_main_calls["argv"] == []


def test_a_dry_run_says_whether_the_starting_weights_are_in_the_cache_and_downloads_nothing(
    monkeypatch, clip_main_calls, hub_cache, export, capsys
):
    """A dry run is made where the Hub can be reached: it must say what the job will find, not fetch gigabytes."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    # A login node: nothing switches the Hub off. A request of the dry run would leave, and conftest fails the test for it.
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)
    snapshot = _cache_repo(hub_cache, "imageomics/bioclip-2", ["open_clip_config.json"])
    dry_run = ["clip_pretrain=paper_vit_l14_bioclip2", f"shards_dir={export}", "dry_run=true"]

    before = hydra_main.main(dry_run), capsys.readouterr().out
    (snapshot / "open_clip_pytorch_model.bin").touch()
    after = hydra_main.main(dry_run), capsys.readouterr().out

    assert (before[0], after[0]) == (0, 0)
    assert (
        f"Starting weights: those of hf-hub:imageomics/bioclip-2 are not in the Hugging Face cache ({hub_cache})" in before[1]
    )
    assert f"Starting weights: {snapshot / 'open_clip_pytorch_model.bin'}\n" in after[1]
    assert sorted(path.name for path in snapshot.iterdir()) == ["open_clip_config.json", "open_clip_pytorch_model.bin"]
    assert clip_main_calls["argv"] == []


def test_a_dry_run_looks_in_the_cache_the_run_is_given(monkeypatch, clip_main_calls, hub_cache, export, tmp_path, capsys):
    """Weights announced from the default cache are not those a run with --cache-dir finds: the job would be refused."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    _cache_repo(hub_cache, "imageomics/bioclip", ["open_clip_config.json", *HUB_WEIGHTS])
    other = tmp_path / "cache of the run"
    dry_run = [
        "clip_pretrain=paper_vit_b16_bioclip",
        f"shards_dir={export}",
        f"+clip_pretrain.cache_dir='{other}'",
        "dry_run=true",
    ]

    before = hydra_main.main(dry_run), capsys.readouterr().out
    snapshot = _cache_repo(other, "imageomics/bioclip", HUB_WEIGHTS[:1])
    after = hydra_main.main(dry_run), capsys.readouterr().out

    assert (before[0], after[0]) == (0, 0)
    assert f"are not in the Hugging Face cache ({other})" in before[1]
    assert f"Starting weights: {snapshot / HUB_WEIGHTS[0]}\n" in after[1]


def test_a_cache_named_from_the_home_directory_is_the_one_a_launch_reads(
    monkeypatch, clip_main_calls, export, tmp_path, capsys
):
    """The download of a launch expands «~»: a dry run that did not would announce a download the job never makes."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    snapshot = _cache_repo(tmp_path / "home" / "hf cache", "imageomics/bioclip", HUB_WEIGHTS[:1])
    run = ["clip_pretrain=paper_vit_b16_bioclip", f"shards_dir={export}", "+clip_pretrain.cache_dir='~/hf cache'"]

    assert hydra_main.main([*run, "dry_run=true"]) == 0
    assert f"Starting weights: {snapshot / HUB_WEIGHTS[0]}\n" in capsys.readouterr().out
    assert hydra_main.hub_cache_dir(validate_argv(["--cache-dir", "~/hf cache"])) == str(tmp_path / "home" / "hf cache")


def test_a_dry_run_says_so_when_the_cache_cannot_be_read(monkeypatch, clip_main_calls, hub_cache, export, capsys):
    """Until it said where the weights are, a dry run did not open the cache: one it cannot read costs a line, no traceback."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    # A file where the client expects the directory of the snapshots: listing it raises an OSError, as does a cache
    # that someone else filled and that may not be read.
    broken = hub_cache / "models--imageomics--bioclip" / "snapshots"
    broken.parent.mkdir(parents=True)
    broken.touch()

    status = hydra_main.main(["clip_pretrain=paper_vit_b16_bioclip", f"shards_dir={export}", "dry_run=true"])

    printed = capsys.readouterr().out
    assert status == 0
    assert "Global batch: 16,384." in printed
    assert f"Starting weights: the Hugging Face cache ({hub_cache}) cannot be read (" in printed
    assert str(broken) in printed, "the file or directory the system refused"


def test_a_dry_run_of_a_member_named_by_architecture_says_nothing_of_the_cache(
    monkeypatch, clip_main_calls, hub_cache, export, capsys
):
    """Upstream stops by itself when the weights of a tag are missing: the front-end has nothing to add for those."""
    monkeypatch.setenv("WORLD_SIZE", "64")

    status = hydra_main.main(["clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}", "dry_run=true"])

    assert status == 0
    assert "Starting weights" not in capsys.readouterr().out


# --------------------------------------------------------------------------------------
# TensorBoard
# --------------------------------------------------------------------------------------


def test_tensorboard_is_refused_before_the_launch_where_it_is_not_installed(monkeypatch, clip_main_calls, export, capsys):
    """Upstream asserts on it on rank 0 once the model and the data are built: a job that waited in the queue for that."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    _tensorboard(monkeypatch, installed=False)

    status = hydra_main.main(["clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}", "tracking.use_tensorboard=true"])

    assert status == 2
    assert clip_main_calls["argv"] == []
    output = capsys.readouterr()
    assert output.err.startswith("error: tracking.use_tensorboard=true needs the tensorboard package")
    assert "uv pip install tensorboard" in output.err
    assert output.err.count("\n") == 1


def test_tensorboard_is_launched_where_it_is_installed(monkeypatch, clip_main_calls, export):
    """The switch is a way to train without a wandb account: it has to work once the package is there."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    _tensorboard(monkeypatch, installed=True)

    status = hydra_main.main(["clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}", "tracking.use_tensorboard=true"])

    assert status == 0
    (argv,) = clip_main_calls["argv"]
    assert argv[argv.index("--report-to") + 1] == "tensorboard"


def test_a_launch_that_does_not_log_to_tensorboard_does_not_need_it(monkeypatch, clip_main_calls, export):
    """The package is no dependency of the project: asking for it of every launch would stop the paper's own, on wandb."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    _tensorboard(monkeypatch, installed=False)

    status = hydra_main.main(["clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}", "tracking.use_wandb=true"])

    assert status == 0
    assert len(clip_main_calls["argv"]) == 1


def test_a_dry_run_says_that_tensorboard_is_missing(monkeypatch, clip_main_calls, export, capsys):
    """The dry run is how a launch is checked before the queue: it has to name what the launch would be refused for."""
    monkeypatch.setenv("WORLD_SIZE", "64")
    _tensorboard(monkeypatch, installed=False)

    status = hydra_main.main(
        ["clip_pretrain=paper_vit_b16_openai", f"shards_dir={export}", "tracking.use_tensorboard=true", "dry_run=true"]
    )

    printed = capsys.readouterr().out
    assert status == 0
    assert "--report-to tensorboard" in printed
    assert "Global batch: 16,384." in printed
    assert "Not launched as it is: tracking.use_tensorboard=true needs the tensorboard package" in printed
