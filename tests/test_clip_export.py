"""
(c) Inria

Tests for the export of a contrastive CLIP checkpoint as an open_clip folder.

The paper's four fine-tuned models are released in the layout upstream's ``push_to_hf_hub``
writes (arXiv:2606.00080; ``project-oceania/CLIP-ViT-B-16.openai-pt.planktonzilla-pt`` and its
siblings). ``planktonzilla.clip_train.export`` writes that folder from a training checkpoint.
These tests pin the two things it has to get right: the configuration it declares for the four
runs of the paper is the released one, byte for byte, and the weights it writes are those of the
checkpoint, read back the way a user of the folder reads them. And what the command does with
the upload it is asked for: after the export, and when it fails the folder stays, with a status
of its own and the command that uploads it. The models here are of a few thousand parameters;
nothing is read from the Hub, and nothing is sent to it.
"""

import hashlib
import json
from pathlib import Path

import httpx2
import huggingface_hub
import open_clip
import pytest
import safetensors.torch
import torch
from hydra import compose, initialize_config_dir

from planktonzilla.clip_train import export
from planktonzilla.clip_train.hydra_main import CONFIG_DIR, CONFIG_NAME, build_argv, validate_argv

OPENAI_MEAN = [0.48145466, 0.4578275, 0.40821073]
OPENAI_STD = [0.26862954, 0.26130258, 0.27577711]
OPENAI_PREPROCESS = {"mean": OPENAI_MEAN, "std": OPENAI_STD, "interpolation": "bicubic", "resize_mode": "shortest"}

# open_clip_config.json of the released models, with the SHA-256 of the file: the two ViT-B/16 repos
# carry the same one, and so do the two ViT-L/14.
RELEASED = {
    "ViT-B-16": (
        {
            "model_cfg": {
                "embed_dim": 512,
                "vision_cfg": {"image_size": 224, "layers": 12, "width": 768, "patch_size": 16},
                "text_cfg": {"context_length": 77, "vocab_size": 49408, "width": 512, "heads": 8, "layers": 12},
            },
            "preprocess_cfg": OPENAI_PREPROCESS,
        },
        "274003b2ce3821652bddd63ad34b01a33f7a249172e2981aa25da4819a005ca5",
    ),
    "ViT-L-14": (
        {
            "model_cfg": {
                "embed_dim": 768,
                "vision_cfg": {"image_size": 224, "layers": 24, "width": 1024, "patch_size": 14},
                "text_cfg": {"context_length": 77, "vocab_size": 49408, "width": 768, "heads": 12, "layers": 12},
            },
            "preprocess_cfg": OPENAI_PREPROCESS,
        },
        "1bf947e96e943fe50efd5c3e26c37f843a2fa3c358967719a68c8a6d17ce68c8",
    ),
}
PAPER_RUNS = {
    "paper_vit_b16_openai": "ViT-B-16",
    "paper_vit_b16_bioclip": "ViT-B-16",
    "paper_vit_l14_laion2b": "ViT-L-14",
    "paper_vit_l14_bioclip2": "ViT-L-14",
}

# An architecture small enough to be built, saved and loaded in every test.
TINY = {
    "embed_dim": 16,
    "vision_cfg": {"image_size": 32, "layers": 1, "width": 16, "patch_size": 16, "head_width": 8},
    "text_cfg": {"context_length": 8, "vocab_size": 64, "width": 16, "heads": 2, "layers": 1},
}
# The tokenizer files of the released folders. Which of them a real tokenizer writes is up to the
# installed transformers (5.x writes two of the five); the stand-in below writes them all.
TOKENIZER_FILES = ("merges.txt", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json")


class TokenizerFiles:
    """Stands in for the CLIP tokenizer of the Hub: writes empty files of the names the released folders carry."""

    def save_pretrained(self, dest):
        for name in TOKENIZER_FILES:
            (Path(dest) / name).write_text("{}", encoding="utf-8")


def _weights(config=TINY, seed=0):
    """The weights of a freshly initialised model of an architecture, by tensor name."""
    torch.manual_seed(seed)
    return open_clip.CLIP(**config).state_dict()


def _save_checkpoint(path, weights):
    """Write weights as upstream's training loop saves an epoch: with the epoch, the run name and an optimizer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": 1, "name": "run", "state_dict": weights, "optimizer": {"state": {}, "param_groups": []}}, path)
    return path


def _same_tensors(left, right):
    return left.keys() == right.keys() and all(torch.equal(left[name], right[name]) for name in left)


def _params_of(member):
    """The arguments upstream records for a run of a paper member, read back from the params.txt it writes."""
    with initialize_config_dir(version_base="1.3", config_dir=CONFIG_DIR, job_name="test_clip_export"):
        cfg = compose(
            config_name=CONFIG_NAME,
            overrides=[
                f"clip_pretrain={member}",
                "clip_pretrain.train_data=/shards/t.tar",
                "clip_pretrain.val_data=/shards/v.tar",
            ],
        )
    args = validate_argv(build_argv(cfg))
    return "".join(f"{name}: {value}\n" for name, value in sorted(vars(args).items()))


@pytest.fixture()
def checkpoint(tmp_path):
    """A training checkpoint of the tiny architecture, and its weights."""
    weights = _weights()
    return _save_checkpoint(tmp_path / "run" / "checkpoints" / "epoch_1.pt", weights), weights


@pytest.fixture()
def run(tmp_path):
    """A finished run of two saved epochs of different weights, the first with the higher validation score."""
    architecture = tmp_path / "architectures" / "tiny"
    architecture.mkdir(parents=True)
    (architecture / "open_clip_config.json").write_text(json.dumps({"model_cfg": TINY}), encoding="utf-8")
    run_dir = tmp_path / "logs" / "tiny-run"
    weights = {epoch: _weights(seed=epoch) for epoch in (1, 2)}
    for epoch, state in weights.items():
        _save_checkpoint(run_dir / "checkpoints" / f"epoch_{epoch}.pt", state)
    scores = [{"val_f1": 0.75, "epoch": 1, "num_samples": 12}, {"val_f1": 0.5, "epoch": 2, "num_samples": 12}]
    (run_dir / "checkpoints" / "results.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in scores), encoding="utf-8"
    )
    params = {
        "force_quick_gelu": False,
        "image_interpolation": "bicubic",
        "image_mean": OPENAI_MEAN,
        "image_resize_mode": "shortest",
        "image_std": OPENAI_STD,
        "model": f"local-dir:{architecture}",
        "name": "tiny-run",
        "pretrained": "",
    }
    (run_dir / "params.txt").write_text("".join(f"{name}: {value}\n" for name, value in params.items()), encoding="utf-8")
    return run_dir, weights


@pytest.fixture()
def hub(monkeypatch):
    """Replace the client of the Hub by a recorder, and the tokenizer it would download by a writer of empty files.

    Returns:
        What the client was asked, in order. It uploads nothing.
    """
    calls = []

    class RecordingApi:
        def create_repo(self, repo_id, **options):
            calls.append(("create_repo", repo_id, options))

        def upload_folder(self, **options):
            calls.append(("upload_folder", options))
            return huggingface_hub.CommitInfo(
                commit_url=f"https://huggingface.co/{options['repo_id']}/commit/0123456789abcdef0123456789abcdef01234567",
                commit_message=options["commit_message"],
                commit_description="",
                oid="0123456789abcdef0123456789abcdef01234567",
            )

    monkeypatch.setattr(huggingface_hub, "HfApi", RecordingApi)
    monkeypatch.setattr(export, "load_tokenizer", TokenizerFiles)
    return calls


def _hub_that_fails(monkeypatch, error):
    """Replace the client of the Hub by one whose first request raises ``error``, and the tokenizer as ``hub`` does."""

    class FailingApi:
        def create_repo(self, repo_id, **options):
            raise error

        def upload_folder(self, **options):
            raise AssertionError("nothing is uploaded to a repository that could not be made")

    monkeypatch.setattr(huggingface_hub, "HfApi", FailingApi)
    monkeypatch.setattr(export, "load_tokenizer", TokenizerFiles)


# --------------------------------------------------------------------------------------
# The configuration declared
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("member", PAPER_RUNS)
def test_the_configuration_exported_for_a_paper_run_is_the_released_one(member, tmp_path):
    """A folder that declares another architecture or preprocessing than the released model is not that model."""
    (tmp_path / "params.txt").write_text(_params_of(member), encoding="utf-8")
    params = export.read_params(tmp_path)
    released, digest = RELEASED[PAPER_RUNS[member]]

    declared = {"model_cfg": export.model_config(params), "preprocess_cfg": export.preprocess_config(params)}

    assert declared == released
    assert hashlib.sha256(json.dumps(declared, indent=2).encode()).hexdigest() == digest, "the file, byte for byte"


def test_a_run_that_forced_quick_gelu_is_exported_as_a_quick_gelu_model():
    """The activation is not in the weights: a folder that forgets it loads without an error, as another model."""
    declared = export.model_config({"model": "ViT-B-16", "force_quick_gelu": "True"})

    assert declared["quick_gelu"] is True
    assert "quick_gelu" not in open_clip.get_model_config("ViT-B-16"), "open_clip's own architecture is left as it is"


def test_a_model_open_clip_does_not_know_is_refused():
    """A run of an architecture that cannot be named has no configuration to declare."""
    with pytest.raises(ValueError, match="ViT-Plankton-99"):
        export.model_config({"model": "ViT-Plankton-99"})


def test_a_run_that_did_not_pin_its_statistics_has_to_be_given_them():
    """Guessing OpenAI's for a run started from LAION-2B weights would declare statistics it did not train with."""
    params = {"model": "ViT-L-14", "image_mean": "None", "image_std": "None"}

    with pytest.raises(ValueError, match="--image-mean"):
        export.preprocess_config(params)

    assert export.preprocess_config(params, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5]) == {
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "interpolation": "bicubic",
        "resize_mode": "shortest",
    }


# --------------------------------------------------------------------------------------
# The folder
# --------------------------------------------------------------------------------------


def test_the_exported_folder_loads_back_the_weights_of_the_checkpoint(checkpoint, tmp_path):
    """The folder is the released artefact: a tensor that differs from the checkpoint's is another model."""
    path, weights = checkpoint
    out = tmp_path / "exported"

    export.export_checkpoint(path, out, TINY, OPENAI_PREPROCESS)

    assert _same_tensors(open_clip.create_model(f"local-dir:{out}").state_dict(), weights)
    assert _same_tensors(safetensors.torch.load_file(out / "open_clip_model.safetensors"), weights)
    assert _same_tensors(torch.load(out / "open_clip_pytorch_model.bin", weights_only=True), weights)
    assert (out / "open_clip_config.json").read_text(encoding="utf-8") == json.dumps(
        {"model_cfg": TINY, "preprocess_cfg": OPENAI_PREPROCESS}, indent=2
    )


def test_the_exported_folder_preprocesses_images_as_declared(checkpoint, tmp_path):
    """A user of the folder gets its preprocessing from it: statistics that do not arrive there are not applied."""
    declared = {**OPENAI_PREPROCESS, "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}

    export.export_checkpoint(checkpoint[0], tmp_path / "exported", TINY, declared)

    _, _, preprocess = open_clip.create_model_and_transforms(f"local-dir:{tmp_path / 'exported'}")
    normalisation = preprocess.transforms[-1]
    assert (list(normalisation.mean), list(normalisation.std)) == ([0.5, 0.5, 0.5], [0.25, 0.25, 0.25])


def test_the_exported_folder_holds_what_a_released_one_does_and_nothing_of_the_export(checkpoint, tmp_path):
    """A released folder is a config, the weights twice and the tokenizer files: no staging file may stay in it."""
    out = tmp_path / "exported"

    export.export_checkpoint(checkpoint[0], out, TINY, OPENAI_PREPROCESS, tokenizer=TokenizerFiles(), info={"epoch": 1})

    weights_and_config = {"open_clip_config.json", "open_clip_model.safetensors", "open_clip_pytorch_model.bin"}
    assert {path.name for path in out.iterdir()} == weights_and_config | set(TOKENIZER_FILES) | {"export_info.json"}
    assert json.loads((out / "export_info.json").read_text(encoding="utf-8")) == {"epoch": 1}
    assert not out.with_name("exported.part").exists()


def test_the_weights_file_can_be_read_by_whoever_can_read_its_neighbours(checkpoint, tmp_path):
    """safetensors writes for the owner alone: a folder exported for a team would open for one person."""
    out = tmp_path / "exported"

    export.export_checkpoint(checkpoint[0], out, TINY, OPENAI_PREPROCESS)

    assert (out / "open_clip_model.safetensors").stat().st_mode == (out / "open_clip_config.json").stat().st_mode


def test_a_checkpoint_of_a_distributed_run_exports_the_same_folder(checkpoint, tmp_path):
    """A run on several GPUs names its tensors `module.<name>`: exported as such, the folder loads nowhere."""
    _, weights = checkpoint
    distributed = _save_checkpoint(
        tmp_path / "ddp" / "epoch_1.pt", {f"module.{name}": tensor for name, tensor in weights.items()}
    )

    export.export_checkpoint(distributed, tmp_path / "exported", TINY, OPENAI_PREPROCESS)

    assert _same_tensors(safetensors.torch.load_file(tmp_path / "exported" / "open_clip_model.safetensors"), weights)


def test_a_checkpoint_of_another_architecture_is_refused_and_leaves_nothing(checkpoint, tmp_path):
    """A wrong architecture must not give a folder: half an export beside the good ones is the one that gets uploaded."""
    wider = {**TINY, "embed_dim": 24}

    with pytest.raises(ValueError, match="not a state of the architecture"):
        export.export_checkpoint(checkpoint[0], tmp_path / "exported", wider, OPENAI_PREPROCESS)

    assert sorted(path.name for path in tmp_path.iterdir()) == ["run"]


def test_a_checkpoint_open_clip_would_resize_to_fit_is_refused(tmp_path):
    """Upstream interpolates position embeddings of another image size without a word: those are not the trained weights."""
    larger_images = {**TINY, "vision_cfg": {**TINY["vision_cfg"], "image_size": 64}}
    path = _save_checkpoint(tmp_path / "run" / "epoch_1.pt", _weights(larger_images))

    with pytest.raises(ValueError, match="does not load unchanged"):
        export.export_checkpoint(path, tmp_path / "exported", TINY, OPENAI_PREPROCESS)

    assert sorted(path.name for path in tmp_path.iterdir()) == ["run"]


@pytest.mark.parametrize("content", [b"", b"PK\x03\x04 a save that was cut short"])
def test_a_file_that_is_not_a_whole_checkpoint_is_refused(tmp_path, content):
    """A job killed while it saved leaves a truncated file: the error has to name it, not be a pickle traceback."""
    path = tmp_path / "epoch_5.pt"
    path.write_bytes(content)

    with pytest.raises(ValueError, match=r"epoch_5\.pt cannot be read as a checkpoint"):
        export.export_checkpoint(path, tmp_path / "exported", TINY, OPENAI_PREPROCESS)

    assert not (tmp_path / "exported").exists()


def test_a_folder_that_holds_something_is_not_written_into(checkpoint, tmp_path):
    """Exporting over an earlier export would leave a folder of files from two checkpoints."""
    out = tmp_path / "exported"
    out.mkdir()
    (out / "open_clip_pytorch_model.bin").write_bytes(b"an earlier export")

    with pytest.raises(FileExistsError, match="exported"):
        export.export_checkpoint(checkpoint[0], out, TINY, OPENAI_PREPROCESS)

    assert [path.name for path in out.iterdir()] == ["open_clip_pytorch_model.bin"]
    assert (out / "open_clip_pytorch_model.bin").read_bytes() == b"an earlier export"


def test_what_an_interrupted_export_left_is_not_part_of_the_next_one(checkpoint, tmp_path):
    """A killed export leaves its unfinished folder: its files must not end up in the folder of the next export."""
    out = tmp_path / "exported"
    out.mkdir()
    out.with_name("exported.part").mkdir()
    (out.with_name("exported.part") / "leftover.bin").write_bytes(b"left by a killed export")

    export.export_checkpoint(checkpoint[0], out, TINY, OPENAI_PREPROCESS)

    assert not (out / "leftover.bin").exists()
    assert (out / "open_clip_model.safetensors").exists()


# --------------------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------------------


def test_the_command_exports_the_epoch_the_paper_rule_selects(run, hub, tmp_path, capsys):
    """Selection and export are one command: it must export the epoch with the highest validation F1, not the last."""
    run_dir, weights = run
    out = tmp_path / "exported"

    status = export.main([str(run_dir), "--out", str(out)])

    assert status == 0
    assert _same_tensors(open_clip.create_model(f"local-dir:{out}").state_dict(), weights[1])
    info = json.loads((out / "export_info.json").read_text(encoding="utf-8"))
    assert (info["run"], info["epoch"]) == ("tiny-run", 1)
    assert info["selection"] == "highest val_f1 of the saved epochs (2 of 2 validated)"
    assert info["validation"] == {"val_f1": 0.75, "epoch": 1, "num_samples": 12}
    assert "Epoch 1 of tiny-run" in capsys.readouterr().out


def test_the_command_exports_another_epoch_when_asked(run, hub, tmp_path):
    """Someone who wants the last epoch, or the authors' epoch 95, must be able to say so, and the folder must say it too."""
    run_dir, weights = run
    out = tmp_path / "exported"

    status = export.main([str(run_dir), "--out", str(out), "--epoch", "2"])

    assert status == 0
    assert _same_tensors(open_clip.create_model(f"local-dir:{out}").state_dict(), weights[2])
    info = json.loads((out / "export_info.json").read_text(encoding="utf-8"))
    assert (info["epoch"], info["selection"], info["validation"]["val_f1"]) == (2, "epoch given", 0.5)


def test_the_command_refuses_an_epoch_that_was_not_saved(run, hub, tmp_path, capsys):
    """An epoch without a checkpoint must fail on its own name, not on a missing file deep in torch.load."""
    status = export.main([str(run[0]), "--out", str(tmp_path / "exported"), "--epoch", "7"])

    assert status == 2
    assert "epoch 7 of the run was not saved" in capsys.readouterr().err
    assert not (tmp_path / "exported").exists()


def test_the_command_declares_the_statistics_given_instead_of_those_of_the_run(run, hub, tmp_path):
    """The LAION-2B run of the paper is released with other statistics than its weights come with: both must be exportable."""
    out = tmp_path / "exported"

    status = export.main(
        [str(run[0]), "--out", str(out), "--image-mean", "0.5", "0.5", "0.5", "--image-std", "0.5", "0.5", "0.5"]
    )

    assert status == 0
    declared = json.loads((out / "open_clip_config.json").read_text(encoding="utf-8"))["preprocess_cfg"]
    assert (declared["mean"], declared["std"]) == ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])


def test_the_exported_folder_does_not_carry_the_directories_of_the_machine(run, hub, tmp_path):
    """The folder is made to be published: where the run was on the cluster is nobody's business."""
    out = tmp_path / "exported"

    export.main([str(run[0]), "--out", str(out)])

    assert json.loads((out / "export_info.json").read_text(encoding="utf-8"))["model"] == "local-dir:tiny"
    for path in out.iterdir():
        assert str(tmp_path).encode() not in path.read_bytes(), path.name


def test_the_command_writes_the_tokenizer_files_unless_told_not_to(run, hub, tmp_path, monkeypatch):
    """The released folders carry the tokenizer files; a machine without access to them must still be able to export."""
    export.main([str(run[0]), "--out", str(tmp_path / "with")])

    def unreachable():
        raise AssertionError("--no-tokenizer-files must not ask for the tokenizer")

    monkeypatch.setattr(export, "load_tokenizer", unreachable)
    status = export.main([str(run[0]), "--out", str(tmp_path / "without"), "--no-tokenizer-files"])

    assert status == 0
    assert set(TOKENIZER_FILES) <= {path.name for path in (tmp_path / "with").iterdir()}
    assert not set(TOKENIZER_FILES) & {path.name for path in (tmp_path / "without").iterdir()}


def test_a_tokenizer_that_cannot_be_read_stops_the_export_with_the_way_around(run, tmp_path, monkeypatch, capsys):
    """On a compute node without network the tokenizer is not there: the error has to name the option that does without."""

    def offline(repo):
        raise OSError(f"{repo} is not in the cache and the Hub cannot be reached")

    monkeypatch.setattr("open_clip.tokenizer.HFTokenizer", offline)

    status = export.main([str(run[0]), "--out", str(tmp_path / "exported")])

    assert status == 2
    assert "--no-tokenizer-files" in capsys.readouterr().err
    assert not (tmp_path / "exported").exists()


def test_nothing_is_uploaded_unless_a_repository_is_named(run, hub, tmp_path):
    """An export must never publish by itself: weights on the Hub cannot be taken back."""
    status = export.main([str(run[0]), "--out", str(tmp_path / "exported")])

    assert status == 0
    assert hub == []


@pytest.mark.parametrize(("flags", "private"), [(["--private"], True), ([], None)])
def test_the_folder_is_uploaded_to_the_repository_named(run, hub, tmp_path, capsys, flags, private):
    """--push-to-hub has to upload the folder just written to a model repo, public only if its owner's default is."""
    out = tmp_path / "exported"

    status = export.main([str(run[0]), "--out", str(out), "--push-to-hub", "some-lab/tiny-run", *flags])

    assert status == 0
    assert hub == [
        # `private=None` leaves the visibility to the owner's default; False would make the repo public whatever it is.
        ("create_repo", "some-lab/tiny-run", {"repo_type": "model", "private": private, "exist_ok": True}),
        (
            "upload_folder",
            {"repo_id": "some-lab/tiny-run", "repo_type": "model", "folder_path": str(out), "commit_message": "Add model"},
        ),
    ]
    assert "Uploaded: https://huggingface.co/some-lab/tiny-run/commit/" in capsys.readouterr().out


def test_an_export_that_fails_uploads_nothing(run, hub, tmp_path):
    """A refused export followed by an upload would publish whatever the folder held before."""
    out = tmp_path / "exported"
    out.mkdir()
    (out / "notes.txt").write_text("not an export", encoding="utf-8")

    status = export.main([str(run[0]), "--out", str(out), "--push-to-hub", "some-lab/tiny-run"])

    assert status == 2
    assert hub == []


@pytest.mark.parametrize(
    "error",
    [
        # An OSError: a machine where nobody logged in to the Hub.
        huggingface_hub.errors.LocalTokenNotFoundError("Token is required (`token=True`), but no token found."),
        # Not an OSError: a Hub that cannot be reached.
        httpx2.ConnectError("[Errno 111] Connection refused"),
    ],
    ids=["no credentials", "no connection"],
)
def test_an_upload_that_fails_leaves_the_folder_and_names_the_command_that_uploads_it(
    run, tmp_path, monkeypatch, capsys, error
):
    """The export is over when the upload starts: reported as an export that failed, the folder gets deleted and redone."""
    run_dir, weights = run
    out = tmp_path / "exported"
    _hub_that_fails(monkeypatch, error)

    status = export.main([str(run_dir), "--out", str(out), "--push-to-hub", "some-lab/tiny-run"])

    assert status == 1, "neither a success, nor the 2 of an export that wrote nothing"
    assert _same_tensors(open_clip.create_model(f"local-dir:{out}").state_dict(), weights[1])
    assert {"export_info.json", *TOKENIZER_FILES} <= {path.name for path in out.iterdir()}
    printed = capsys.readouterr()
    assert "Uploaded" not in printed.out
    assert printed.err.startswith(f"error: {out} is written and complete, and its upload to some-lab/tiny-run failed (")
    assert f"{type(error).__name__}: {error}" in printed.err, "what the client said"
    assert f"`hf upload some-lab/tiny-run {out}`" in printed.err
    assert printed.err.count("\n") == 1, "one line"


def test_the_command_named_for_a_failed_upload_keeps_the_repository_private(run, tmp_path, monkeypatch, capsys):
    """Someone who asked for a private repository pastes the command as it is: without --private the weights go public."""
    out = tmp_path / "of a team" / "exported"
    _hub_that_fails(monkeypatch, httpx2.ConnectError("[Errno 111] Connection refused"))

    status = export.main([str(run[0]), "--out", str(out), "--push-to-hub", "some-lab/tiny-run", "--private"])

    assert status == 1
    # Quoted for a shell: the directory has a space in its name.
    assert f"`hf upload some-lab/tiny-run '{out}' --private`" in capsys.readouterr().err


def test_a_failed_upload_does_not_print_the_token_its_error_quotes(run, tmp_path, monkeypatch, capsys):
    """A token saved with its line end is refused as a header, and the error quotes it: this goes to a terminal and a log."""
    made_up = "hf_" + "MadeUpForThisTestOnly" * 2
    refused = httpx2.LocalProtocolError(f"Illegal header value {('Bearer ' + made_up + chr(10)).encode()!r}")
    _hub_that_fails(monkeypatch, refused)

    status = export.main([str(run[0]), "--out", str(tmp_path / "exported"), "--push-to-hub", "some-lab/tiny-run"])

    printed = capsys.readouterr()
    assert status == 1
    assert made_up not in printed.err + printed.out
    assert "Bearer" not in printed.err
    assert "check HF_TOKEN" in printed.err, "what to do about it is said instead"


def test_private_without_a_repository_is_a_usage_error(run, tmp_path):
    """--private alone would be read as "this export is private", which an export to a local folder cannot promise."""
    with pytest.raises(SystemExit) as usage:
        export.main([str(run[0]), "--out", str(tmp_path / "exported"), "--private"])

    assert usage.value.code == 2
    assert not (tmp_path / "exported").exists()
