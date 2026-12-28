"""
(c) Inria

Export a checkpoint of a contrastive CLIP run as the paper's models are released.

The four fine-tuned models of the paper (arXiv:2606.00080) are published as open_clip folders,
``project-oceania/CLIP-ViT-B-16.openai-pt.planktonzilla-pt`` and its three siblings:

- ``open_clip_config.json``, the architecture and the preprocessing;
- ``open_clip_model.safetensors`` and ``open_clip_pytorch_model.bin``, the weights, twice;
- the files of the CLIP tokenizer.

A run of ``pz_train_clip`` leaves training checkpoints instead, ``checkpoints/epoch_<n>.pt``:
the weights with the state of the optimizer, three times the size, which load only into an
architecture named beside them. This module writes the folder from one of them, the one the
paper's rule selects (``planktonzilla.clip_train.select``) unless an epoch is given. It is what
upstream's ``open_clip.push_to_hf_hub`` uploads, written locally::

    pz_export_clip logs/CLIP-ViT-B-16.openai-pt.planktonzilla-pt \\
        --out models/CLIP-ViT-B-16.openai-pt.planktonzilla-pt

The folder then loads as ``open_clip.create_model_and_transforms("local-dir:<folder>")``, the
way ``hf-hub:project-oceania/...`` loads a released one. Nothing is uploaded unless
``--push-to-hub`` names a repository. The upload comes after the export and cannot undo it:
when it fails the folder stays, complete, and the command names the one that uploads it.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shlex
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import open_clip
import safetensors.torch
import torch
from open_clip.constants import HF_CONFIG_NAME, HF_SAFE_WEIGHTS_NAME, HF_WEIGHTS_NAME

from planktonzilla.clip_train.select import METRIC, checkpoint_path, read_results, select_best_checkpoint
from planktonzilla.dataset_import.source_backup import hub_error_text

PARAMS_FILE = "params.txt"
INFO_FILE = "export_info.json"

# Starting points named by a Hub repo whose architecture is one of open_clip's own, which is
# also the one the released fine-tuned models declare. Naming it here spares the export a read
# of the Hub; any other `hf-hub:` model is asked for its config.
ARCH_BY_MODEL = {
    "hf-hub:imageomics/bioclip": "ViT-B-16",
    "hf-hub:imageomics/bioclip-2": "ViT-L-14",
}

# Where upstream's `push_to_hf_hub` takes the tokenizer files of a model with the CLIP tokenizer.
TOKENIZER_REPO = "openai/clip-vit-large-patch14"


class SavesTokenizerFiles(Protocol):
    """What the export asks of a tokenizer: to write its files in a directory."""

    def save_pretrained(self, dest: Path) -> None:
        """Write the tokenizer files in ``dest``."""


def read_params(run_dir: Path) -> dict[str, str]:
    """Read the arguments upstream recorded for a run, ``<run_dir>/params.txt``.

    Returns:
        ``{argument: value}``, the values as upstream printed them (``None`` for an argument
        that was not given).

    Raises:
        FileNotFoundError: if the directory has no ``params.txt``.
    """
    params_file = Path(run_dir) / PARAMS_FILE
    if not params_file.is_file():
        raise FileNotFoundError(f"{params_file} does not exist: {run_dir} is not the directory of a run.")
    params = {}
    for line in params_file.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.partition(": ")
        if separator:
            params[name] = value
    return params


def _given(params: dict[str, str], name: str) -> str | None:
    """The value of an argument of the run, or ``None`` when the run was not given one."""
    value = params.get(name)
    return None if value in ("None", "") else value


def _without_directories(source: str | None) -> str | None:
    """A model or weights source as an exported folder may carry it: without this machine's paths.

    A Hub repo, an architecture and a pretrained tag are kept; of a ``local-dir:`` folder or a
    checkpoint file only the name is.
    """
    if source is None or source.startswith("hf-hub:"):
        return source
    schema, separator, location = source.rpartition(":")
    return schema + separator + Path(location).name


def model_config(params: dict[str, str]) -> dict:
    """The architecture a run trained, as the ``model_cfg`` of an ``open_clip_config.json``.

    Args:
        params: The arguments of the run (see :func:`read_params`).

    Raises:
        ValueError: if open_clip has no architecture under the name the run gave its model.
    """
    model = params["model"]
    config = open_clip.get_model_config(ARCH_BY_MODEL.get(model, model))
    if config is None:
        raise ValueError(f"The model of the run, {model}, is not an architecture open_clip knows.")
    if params.get("force_quick_gelu") == "True":
        config["quick_gelu"] = True
    return config


def preprocess_config(
    params: dict[str, str], image_mean: Sequence[float] | None = None, image_std: Sequence[float] | None = None
) -> dict:
    """The preprocessing to declare for a run, as the ``preprocess_cfg`` of an ``open_clip_config.json``.

    It is the one the run trained with, so that a model is evaluated as it was trained. The run
    records its statistics when its configuration pins them, which the paper's four do; one
    that left them to its starting weights does not say what it used, and they have to be given.
    The interpolation and the resize mode are the run's when it gave any, else upstream's
    defaults, which are those of every CLIP starting point.

    Args:
        params: The arguments of the run (see :func:`read_params`).
        image_mean: Statistics to declare instead of the run's.
        image_std: Likewise.

    Raises:
        ValueError: if the run did not record its statistics and none are given.
    """
    mean = list(image_mean) if image_mean else json.loads(_given(params, "image_mean") or "null")
    std = list(image_std) if image_std else json.loads(_given(params, "image_std") or "null")
    if mean is None or std is None:
        raise ValueError(
            "The run did not pin its image normalisation (no image_mean / image_std in its params.txt), so what it "
            "trained with depends on its starting weights. Give the two: --image-mean ... --image-std ..."
        )
    defaults = open_clip.transform.PreprocessCfg()
    return {
        "mean": mean,
        "std": std,
        "interpolation": _given(params, "image_interpolation") or defaults.interpolation,
        "resize_mode": _given(params, "image_resize_mode") or defaults.resize_mode,
    }


def export_checkpoint(
    checkpoint: Path,
    out_dir: Path,
    model_cfg: dict,
    preprocess_cfg: dict,
    tokenizer: SavesTokenizerFiles | None = None,
    info: dict | None = None,
) -> None:
    """Write a training checkpoint as an open_clip folder, in the layout of the Hub.

    The folder is loaded back the way its users will load it and compared with the checkpoint
    before it gets its name, so a folder that exists holds exactly the weights of the
    checkpoint, in an architecture that takes them.

    Args:
        checkpoint: A checkpoint of upstream's training loop (``epoch_<n>.pt``).
        out_dir: The folder to write. It must not exist yet, or be empty.
        model_cfg: The architecture of the checkpoint (see :func:`model_config`).
        preprocess_cfg: The preprocessing to declare (see :func:`preprocess_config`).
        tokenizer: Writes the tokenizer files; ``None`` for a folder without them, which
            open_clip loads as well.
        info: Where the weights come from, written as ``export_info.json``.

    Raises:
        FileExistsError: if ``out_dir`` holds something already.
        ValueError: if the checkpoint is not a state of the architecture.
    """
    checkpoint, out_dir = Path(checkpoint), Path(out_dir)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise FileExistsError(f"{out_dir} exists and is not empty: the export wants a folder of its own.")

    try:
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    except (RuntimeError, EOFError, KeyError, TypeError, pickle.UnpicklingError) as error:
        raise ValueError(
            f"{checkpoint} cannot be read as a checkpoint of the training loop ({error!r}). A save that was interrupted?"
        ) from error
    # A model wrapped for distributed training names its tensors `module.<name>`.
    state_dict = {name.removeprefix("module."): tensor for name, tensor in state_dict.items()}

    staging = out_dir.with_name(out_dir.name + ".part")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        config = {"model_cfg": model_cfg, "preprocess_cfg": preprocess_cfg}
        (staging / HF_CONFIG_NAME).write_text(json.dumps(config, indent=2), encoding="utf-8")
        safetensors.torch.save_file(state_dict, staging / HF_SAFE_WEIGHTS_NAME)
        # safetensors writes a file only its owner can read, whatever the umask: give it the
        # permissions of its neighbours, or nobody else can load a folder exported for a team.
        shutil.copymode(staging / HF_CONFIG_NAME, staging / HF_SAFE_WEIGHTS_NAME)

        try:
            loaded = open_clip.create_model(f"local-dir:{staging}").state_dict()
        except RuntimeError as error:
            raise ValueError(f"{checkpoint} is not a state of the architecture of its run: {error}") from error
        # Upstream resizes position embeddings of another size instead of refusing them.
        if loaded.keys() != state_dict.keys() or not all(torch.equal(loaded[name], state_dict[name]) for name in loaded):
            raise ValueError(f"{checkpoint} does not load unchanged in the architecture of its run.")

        # The object upstream pickles, so that the file is the one its own export writes.
        torch.save(loaded, staging / HF_WEIGHTS_NAME)
        if tokenizer is not None:
            tokenizer.save_pretrained(staging)
        if info is not None:
            (staging / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        os.replace(staging, out_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def load_tokenizer() -> SavesTokenizerFiles:
    """The tokenizer whose files the released folders carry, from the Hub or its local cache.

    It is the one upstream's ``push_to_hf_hub`` saves beside a model with the CLIP tokenizer.
    Which files it writes is up to the installed ``transformers``: 5.x writes
    ``tokenizer.json`` and ``tokenizer_config.json``, where the released folders, made with an
    earlier one, also have ``vocab.json``, ``merges.txt`` and ``special_tokens_map.json``.
    open_clip reads none of them for these models: their config names no Hub tokenizer, so it
    uses its own.

    Raises:
        OSError: if the tokenizer is neither on the Hub nor in its cache.
    """
    from open_clip.tokenizer import HFTokenizer

    try:
        return HFTokenizer(TOKENIZER_REPO)
    except (OSError, ValueError) as error:
        raise OSError(
            f"The tokenizer files of the released folders are those of {TOKENIZER_REPO}, which could not be read from "
            f"the Hub or its cache ({error}). --no-tokenizer-files exports without them: open_clip does not need them "
            "to load the folder."
        ) from error


def push_to_hub(folder: Path, repo_id: str, private: bool = False) -> str:
    """Upload an exported folder to a model repository of the Hub, created when it does not exist.

    The credentials are the ones ``huggingface_hub`` finds: ``HF_TOKEN``, or a saved login.

    Args:
        folder: A folder written by :func:`export_checkpoint`.
        repo_id: ``<user or organisation>/<name>``.
        private: Create the repository private. Without it, it gets the default visibility of
            its owner.

    Returns:
        The URL of the commit.

    Raises:
        Exception: whatever the client raises, and not only ``OSError``: no credentials, a
            repository the account may not write to, a Hub that cannot be reached. The folder
            is as it was.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private or None, exist_ok=True)
    commit = api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(folder), commit_message="Add model")
    return commit.commit_url


def upload_command(folder: Path, repo_id: str, private: bool = False) -> str:
    """The command of the Hub's client that uploads an exported folder as :func:`push_to_hub` does.

    For a folder whose upload failed: ``pz_export_clip`` cannot be run again for it, since it
    exports before it uploads and refuses a folder that exists. ``hf upload`` puts the content
    of the folder at the root of a model repository, which it creates when it does not exist.

    Returns:
        The command, quoted for a shell.
    """
    return shlex.join(["hf", "upload", repo_id, str(folder), *(["--private"] if private else [])])


def _validation_scores(run_dir: Path, epoch: int) -> dict | None:
    """The validation scores of an epoch of a run, or ``None`` when it was not validated."""
    try:
        return read_results(run_dir).get(epoch)
    except FileNotFoundError:
        return None


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Exits ``0`` when the folder is written, and uploaded where that was asked; ``2`` when the
    run does not allow the export, and nothing is written then; ``1`` when the folder is
    written and its upload failed: the folder is complete, and the error names the command that
    uploads it.
    """
    parser = argparse.ArgumentParser(
        description="Export a checkpoint of a pz_train_clip run as an open_clip folder, in the layout of the Hub."
    )
    parser.add_argument("run_dir", type=Path, help="The run directory: <paths.log_dir>/<clip_pretrain.name>.")
    parser.add_argument("--out", type=Path, required=True, help="The folder to write; it must not exist, or be empty.")
    parser.add_argument(
        "--epoch", type=int, default=None, help=f"Export this saved epoch instead of the one with the highest {METRIC}."
    )
    parser.add_argument(
        "--image-mean", type=float, nargs="+", default=None, help="Declare these statistics instead of the run's."
    )
    parser.add_argument("--image-std", type=float, nargs="+", default=None, help="Likewise.")
    parser.add_argument(
        "--no-tokenizer-files",
        action="store_true",
        help=f"Leave out the tokenizer files, which are read from {TOKENIZER_REPO} on the Hub or in its cache.",
    )
    parser.add_argument("--push-to-hub", metavar="REPO_ID", default=None, help="Also upload the folder to this model repo.")
    parser.add_argument("--private", action="store_true", help="With --push-to-hub: create the repo private.")
    args = parser.parse_args(argv)
    if args.private and not args.push_to_hub:
        parser.error("--private goes with --push-to-hub")

    try:
        params = read_params(args.run_dir)
        if args.epoch is None:
            choice = select_best_checkpoint(args.run_dir)
            epoch, checkpoint = choice.epoch, choice.checkpoint
            selection = f"highest {METRIC} of the saved epochs ({len(choice.saved_epochs)} of {len(choice.scores)} validated)"
        else:
            epoch, checkpoint = args.epoch, checkpoint_path(args.run_dir, args.epoch)
            selection = "epoch given"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"{checkpoint} does not exist: epoch {epoch} of the run was not saved.")
        info = {
            "run": params.get("name"),
            "model": _without_directories(params["model"]),
            "pretrained": _without_directories(_given(params, "pretrained")),
            "epoch": epoch,
            "selection": selection,
            "validation": _validation_scores(args.run_dir, epoch),
            "open_clip": open_clip.__version__,
            "torch": torch.__version__,
        }
        export_checkpoint(
            checkpoint,
            args.out,
            model_config(params),
            preprocess_config(params, args.image_mean, args.image_std),
            tokenizer=None if args.no_tokenizer_files else load_tokenizer(),
            info=info,
        )
        print(f"Epoch {epoch} of {info['run']} ({selection}) is exported to {args.out}:")
        print("\n".join(f"  {path.name}" for path in sorted(args.out.iterdir())))
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.push_to_hub:
        try:
            print(f"Uploaded: {push_to_hub(args.out, args.push_to_hub, private=args.private)}")
        # Every error of the client, not OSError alone: a connection that cannot be made is none, and
        # whatever stopped the upload the folder is there.
        except Exception as error:
            # The client's words on one line, without the query of a signed address or a credential they may quote.
            print(
                f"error: {args.out} is written and complete, and its upload to {args.push_to_hub} failed "
                f"({hub_error_text(error)}). Upload the folder as it is: "
                f"`{upload_command(args.out, args.push_to_hub, private=args.private)}`. This command cannot be run "
                "again for it: it would export anew, and refuses a folder that exists.",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
