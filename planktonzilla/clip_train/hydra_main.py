"""
(c) Inria

Hydra front-end for the contrastive CLIP pretraining path.

``planktonzilla.clip_train.main`` delegates to upstream ``open_clip_train.main``, which is
argparse-only — so the ``configs/`` tree, and in particular the ``tracking`` group that
``pz_train`` honours, never reached it. This module closes that gap: it composes the Hydra
config, renders it into the upstream argv list, validates that list against upstream's own
parser, and then calls ``clip_train.main.main(argv)``. ``main()`` already accepts
``args: list[str] | None``, so no upstream change is needed — that parameter is the seam.

Three keys of the root config are the front-end's own and are never rendered: ``shards_dir``
(the shard patterns and sample counts are read off a directory of shards instead of being
written by hand), ``global_batch_size`` (a launch whose processes x per-GPU batch x
accumulation gives another number is refused) and ``dry_run`` (print the command, launch
nothing).

Two more things stop a launch here, because upstream finds them too late or not at all:
TensorBoard asked for where the package is not installed, and a model named by a Hub repo
(``hf-hub:<repo>``) whose starting weights cannot be read, which upstream would train from
random weights with a warning.

Deliberately NOT a ``@hydra.main`` entry point. This path runs under
``torchrun --nproc_per_node=4 --nnodes=16``, i.e. 64 processes, and
``configs/hydra/default.yaml`` builds its run directory from ``${now:...}`` — every rank
would evaluate that independently and create its own timestamped output directory. Using
``initialize_config_dir`` + ``compose`` gives the same configuration with no output-directory
creation and no working-directory change, which is what a distributed launcher needs.
Overrides are still taken from the command line in the usual Hydra ``key=value`` form.

Usage, for one of the paper's four models (``configs/clip_pretrain/paper*.yaml``)::

    torchrun --nproc_per_node=4 -m planktonzilla.clip_train.hydra_main \\
        clip_pretrain=paper_vit_b16_openai shards_dir=/path/shards \\
        clip_pretrain.batch_size=512 clip_pretrain.accum_freq=8 tracking.use_wandb=true

and for any other run, with the shard pattern written out::

    torchrun --nproc_per_node=4 -m planktonzilla.clip_train.hydra_main \\
        "clip_pretrain.train_data='/path/shards/train/shard_{00000..01771}.tar'" \\
        tracking.use_wandb=true

Note the *inner* single quotes around the shard pattern. Hydra's override grammar rejects a
bare ``{`` and ``..``, which every webdataset shard pattern contains, so the value has to
reach Hydra already quoted — the outer quotes are consumed by the shell. ``shards_dir`` has
no such need.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import sys
from pathlib import Path

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

from planktonzilla.utils import resolvers as _resolvers  # noqa: F401  (registers the resolvers the configurations use)
from planktonzilla.utils.logger import get_pylogger

log = get_pylogger(__name__)

CONFIG_DIR = str(root / "configs")
CONFIG_NAME = "train_clip.yaml"

# Backends the Hydra `tracking` group offers that upstream open_clip_train cannot reach.
# Upstream's only sink is `--report-to`, which accepts 'wandb' and 'tensorboard'.
UNSUPPORTED_BACKENDS = {
    "use_mlflow": "mlflow",
    "use_trackio": "trackio",
}

# Where an export keeps each split under `shards_dir`, and the keys of `clip_pretrain` that
# the split fills: its shard pattern and its number of samples.
SHARD_SPLITS = (
    ("train", "train_data", "train_num_samples"),
    ("validation", "val_data", "val_num_samples"),
)
# Shard file name -> number of samples, beside the shards. Upstream reads the same file for
# the training split when it is given no count.
SIZES_FILE = "sizes.json"

# How upstream names a model whose architecture and starting weights are those of a Hub repo
# (open_clip.factory.HF_HUB_PREFIX). Restated: importing upstream's costs the import of all of
# open_clip, seconds a dry run would pay to learn that its model is no such repo.
HUB_MODEL_PREFIX = "hf-hub:"


def render_argv(params: DictConfig) -> list[str]:
    """Render a config section into upstream ``open_clip_train`` CLI arguments.

    Each key becomes its ``--kebab-case`` flag. Values are rendered by type:

    - ``True`` emits the bare flag, matching upstream's ``store_true`` arguments;
    - ``False`` and ``null`` omit the flag entirely, so the upstream default stands;
    - a list emits the flag followed by one argument per element, which is how upstream's
      ``nargs`` flags are given (``image_mean: [0.5, 0.5, 0.5]`` -> ``--image-mean 0.5 0.5 0.5``);
    - a mapping emits the flag followed by one ``key=value`` argument per entry, the form of
      upstream's ``--aug-cfg``;
    - anything else emits ``--flag`` followed by ``str(value)``. Numbers written in YAML
      as ``1e-4`` reach argparse as the string ``"1e-4"``, which its ``type=float``
      parses correctly.

    Raises:
        ValueError: if a mandatory key (``???``) was never given a value, naming every
            such key at once rather than failing on the first one; or if the section tries
            to set ``report_to``, which is owned by the `tracking` group so that there is
            exactly one place metric logging is configured.
    """
    if "report_to" in params:
        raise ValueError(
            "clip_pretrain.report_to is not accepted: metric logging is configured through the "
            "`tracking` group (tracking.use_wandb / tracking.use_tensorboard) so that pz_train and "
            "pz_train_clip share one switch. Remove it from the clip_pretrain config."
        )

    missing = [key for key in params if OmegaConf.is_missing(params, key)]
    if missing:
        raise ValueError(
            f"clip_pretrain has {len(missing)} mandatory value(s) still unset: {sorted(missing)}. "
            f"Supply them on the command line, e.g. clip_pretrain.{min(missing)}=..."
        )

    argv: list[str] = []
    for key, value in params.items():
        if value is None or value is False:
            continue
        flag = "--" + str(key).replace("_", "-")
        if value is True:
            argv.append(flag)
        elif isinstance(value, (ListConfig, list, tuple)):
            argv.append(flag)
            argv.extend(str(item) for item in value)
        elif isinstance(value, (DictConfig, dict)):
            argv.append(flag)
            argv.extend(f"{name}={item}" for name, item in value.items())
        else:
            argv.extend([flag, str(value)])
    return argv


def render_tracking_argv(tracking: DictConfig) -> list[str]:
    """Translate the Hydra `tracking` group into upstream's ``--report-to`` flags.

    Upstream derives its sinks as ``args.wandb = 'wandb' in args.report_to`` (and likewise
    for tensorboard) from a flag that defaults to the empty string — so omitting
    ``--report-to`` silently disables all metric logging, which is what
    ``scripts/train_clip.sh`` was doing.

    Backends the `tracking` group offers but upstream has no sink for are reported with a
    warning rather than dropped silently; a request to log to mlflow that quietly does
    nothing is worse than a noisy one.
    """
    argv: list[str] = []
    report_to = []

    if tracking.get("use_wandb", False):
        report_to.append("wandb")
    if tracking.get("use_tensorboard", False):
        report_to.append("tensorboard")

    for key, name in UNSUPPORTED_BACKENDS.items():
        if tracking.get(key, False):
            log.warning(
                f"⚠️ tracking.{key}=true, but upstream open_clip_train has no {name} sink — it "
                f"reports only to wandb and tensorboard. Metrics will NOT reach {name} on the "
                f"contrastive path. Use tracking.use_wandb or tracking.use_tensorboard instead."
            )

    if report_to:
        argv.extend(["--report-to", ",".join(report_to)])
        if "wandb" in report_to:
            project = tracking.get("wandb_project", None)
            if project:
                argv.extend(["--wandb-project-name", str(project)])
    else:
        log.warning(
            "⚠️ No tracking backend is enabled, so no metrics will be logged. Set "
            "tracking.use_wandb=true or tracking.use_tensorboard=true to record this run."
        )

    return argv


def build_argv(cfg: DictConfig) -> list[str]:
    """Assemble the full upstream argv from the composed config."""
    argv = render_argv(cfg.clip_pretrain)
    argv += render_tracking_argv(cfg.tracking)
    log_dir = cfg.get("paths", {}).get("log_dir", None)
    if log_dir:
        argv += ["--logs", str(log_dir)]
    return argv


def validate_argv(argv: list[str]) -> argparse.Namespace:
    """Parse the rendered argv with upstream's own parser, so a bad key fails before launch.

    Cheaper than discovering a typo after a 16-node job has been scheduled, and it keeps
    this module honest about upstream's flag set without duplicating it.

    Returns:
        Upstream's parsed arguments, its defaults filled in: what the run will use.
    """
    from open_clip_train.params import parse_args

    return parse_args(argv)


def find_shards(split_dir: Path) -> tuple[str, int | None]:
    """Describe the shards of one split directory the way upstream takes them.

    Args:
        split_dir: A directory holding ``shard_00000.tar``, ``shard_00001.tar``, ...

    Returns:
        The brace pattern that names every shard of the directory (the file itself when there
        is one), and the number of samples they hold: the total of the directory's
        ``sizes.json``, or ``None`` when it has none (an export of
        ``save_planktonzilla_for_clip.py``, which writes no counts).

    Upstream cuts what it is given at every ``::`` and expands each piece with ``braceexpand``,
    where a backslash makes the next character literal. So a brace or a backslash in the path
    of the directory is written with a backslash before it, as
    :func:`planktonzilla.paper.experiment_data.shard_pattern` writes the pattern an export
    records; left as it is, the pattern would name files that do not exist.

    Raises:
        FileNotFoundError: if the directory does not exist or holds no shard.
        ValueError: if the numbering has a gap, or ``sizes.json`` lists other shards than the
            directory holds: either way an export that did not finish, which would train on a
            part of the split without a word. Also if the path of the directory holds ``::``,
            which no pattern can name.
    """
    if "::" in str(split_dir):
        raise ValueError(
            f"open_clip reads «::» in a shard pattern as the border between two patterns, so no pattern can name the "
            f"shards of {split_dir}. Keep the shards in a directory without «::» in its path."
        )
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"{split_dir} does not exist. shards_dir is read as `pz_paper export-clip` writes it: <shards_dir>/train/"
            "shard_00000.tar ... and <shards_dir>/validation/shard_00000.tar ... (the validation split is in "
            "«validation», not «val»). Export the shards first, or point shards_dir at them."
        )
    names = sorted(path.name for path in split_dir.glob("shard_*.tar"))
    if not names:
        raise FileNotFoundError(f"{split_dir} holds no shard_*.tar file.")
    expected = [f"shard_{index:05d}.tar" for index in range(len(names))]
    if names != expected:
        absent = next(name for name in expected if name not in names)
        raise ValueError(
            f"The {len(names)} shards of {split_dir} are not numbered from shard_00000.tar without a gap: "
            f"{absent} is not there. An export that did not finish?"
        )

    samples = None
    sizes_file = split_dir / SIZES_FILE
    if sizes_file.is_file():
        sizes = json.loads(sizes_file.read_text(encoding="utf-8"))
        if sorted(sizes) != names:
            raise ValueError(
                f"{sizes_file} lists {len(sizes)} shards and the directory holds {len(names)}, or others: "
                "an export that did not finish?"
            )
        samples = sum(int(size) for size in sizes.values())

    last = len(names) - 1
    pattern = names[0] if last == 0 else "shard_{" + f"{0:05d}..{last:05d}" + "}.tar"
    return re.sub(r"([\\{}])", r"\\\1", str(split_dir)) + "/" + pattern, samples


def _unset(params: DictConfig, key: str) -> bool:
    """Whether ``key`` is absent from ``params``, mandatory and not given (``???``), or null."""
    return key not in params or params[key] is None


def resolve_shards(cfg: DictConfig) -> None:
    """Point the run at the shards under ``cfg.shards_dir``, wherever the config does not say.

    For each of the two splits, a shard pattern given explicitly (``clip_pretrain.train_data``,
    ``clip_pretrain.val_data``) is left alone, with its sample count. Otherwise the pattern is
    read off ``<shards_dir>/train`` or ``<shards_dir>/validation``, and so is the sample count
    unless one is given. Does nothing when ``shards_dir`` is null.

    The count is wanted for both splits. Upstream cannot train without the training one; with
    the validation one, a validation that read fewer samples says so (see ``evaluate``).

    Raises:
        FileNotFoundError: if a split to read has no directory or no shard.
        ValueError: if its shards are not a complete export (see :func:`find_shards`), or come
            without ``sizes.json`` and without a count in the config.
    """
    if cfg.shards_dir is None:
        return
    shards_dir = Path(str(cfg.shards_dir)).expanduser()
    params = cfg.clip_pretrain
    with open_dict(params):
        for split, data_key, count_key in SHARD_SPLITS:
            if not _unset(params, data_key):
                continue
            pattern, samples = find_shards(shards_dir / split)
            params[data_key] = pattern
            if _unset(params, count_key):
                params[count_key] = samples
            if params[count_key] is None:
                raise ValueError(
                    f"{shards_dir / split} has no {SIZES_FILE}, so the number of its samples is not known. Either the "
                    "export did not finish (`pz_paper export-clip` writes that file last), or it was made by "
                    f"save_planktonzilla_for_clip.py, which writes none: then give the number, clip_pretrain.{count_key}=..."
                )
            log.info(f"{split}: {params[count_key]:,} samples, {pattern}")


def check_global_batch_size(expected: int | None, args: argparse.Namespace) -> int:
    """Return the global batch a launch trains with, refusing one the configuration does not fix.

    The global batch is what one optimizer step sees over all processes: upstream's
    ``--batch-size`` is per process, and with ``--accum-freq`` the features of the accumulated
    batches all enter the contrastive loss, so it is processes x batch size x accumulation.
    The number of processes is the one upstream trains with. It trains over several when
    ``WORLD_SIZE`` (which torchrun sets) or else ``SLURM_NTASKS`` is above one, or when told
    ``--horovod``, and reads their number from the environment then. The size of an MPI launch
    alone (``PMI_SIZE``, ``OMPI_COMM_WORLD_SIZE``) does not make it do so: without ``--horovod``
    upstream makes every process of an ``mpirun`` a run of its own, of one process.

    Args:
        expected: The global batch the run must have, or ``None`` when the config fixes none.
        args: Upstream's parsed arguments (see :func:`validate_argv`).

    Returns:
        The global batch of this launch.

    Raises:
        ValueError: if it is not ``expected``. The message names the batch size that fits this
            number of processes.
    """
    from open_clip_train.distributed import is_using_distributed, world_info_from_env

    # world_info_from_env alone also reads the size of an MPI launch, which upstream trains over
    # only when told to (--horovod): asked as upstream asks, or the check counts processes that
    # will not share a step.
    processes = world_info_from_env()[2] if args.horovod or is_using_distributed() else 1
    actual = processes * args.batch_size * args.accum_freq
    if expected is None or actual == expected:
        return actual

    message = (
        f"This launch would train with a global batch of {actual:,} ({processes} process(es) x batch_size "
        f"{args.batch_size} x accum_freq {args.accum_freq}), and the configuration fixes it at {expected:,} "
        "(global_batch_size). "
    )
    per_process, remainder = divmod(expected, processes)
    if remainder:
        message += f"No batch size gives it on {processes} processes: their number has to divide it. "
    else:
        message += f"On {processes} process(es) use clip_pretrain.batch_size={per_process} clip_pretrain.accum_freq=1"
        steps, uneven = divmod(per_process, args.batch_size)
        if steps > 1 and not uneven:
            message += (
                f", or, where {per_process} images do not fit on a GPU, clip_pretrain.batch_size={args.batch_size} "
                f"clip_pretrain.accum_freq={steps}"
            )
        message += ". "
    raise ValueError(message + "global_batch_size=null removes the check, and trains another recipe.")


def check_tensorboard(args: argparse.Namespace) -> None:
    """Refuse a launch that logs to TensorBoard where the ``tensorboard`` package is not installed.

    The project does not depend on it. Upstream finds out by an assertion on rank 0, once the
    model and the data are built and the run directory is made: after the wait in the queue,
    and leaving a directory for which the next launch of the run is refused.

    Args:
        args: Upstream's parsed arguments (see :func:`validate_argv`).

    Raises:
        ValueError: if the run reports to tensorboard and the package cannot be imported.
    """
    if "tensorboard" in args.report_to and importlib.util.find_spec("tensorboard") is None:
        raise ValueError(
            "tracking.use_tensorboard=true needs the tensorboard package, which is not installed: it is not a "
            "dependency of the project. Install it in the environment of the run (`uv pip install tensorboard`; a "
            "plain `uv sync` removes it again), or log to wandb instead (tracking.use_wandb=true "
            "tracking.use_tensorboard=false)."
        )


def resume_checkpoint(args: argparse.Namespace) -> str | None:
    """The checkpoint a launch continues from, or ``None`` when it starts from its starting weights.

    ``--resume <file>`` names the checkpoint. ``--resume latest`` leaves it to upstream, which
    takes the newest one of the run directory and starts afresh when there is none yet: the
    first launch of a run that is always submitted with ``clip_pretrain.resume=latest``. The
    lookup made here is upstream's own, for a run directory on this machine. A run that is
    synchronised with a remote store (``--remote-sync``) keeps its checkpoints there and is not
    looked up: it counts as starting afresh.

    Args:
        args: Upstream's parsed arguments (see :func:`validate_argv`).
    """
    if args.resume != "latest":
        return args.resume or None
    if args.name is None or args.remote_sync is not None:
        return None

    from open_clip_train.main import LATEST_CHECKPOINT_NAME, get_latest_checkpoint

    checkpoints = os.path.join(args.logs, args.name, "checkpoints")
    if args.save_most_recent:
        latest = os.path.join(checkpoints, LATEST_CHECKPOINT_NAME)
        return latest if os.path.exists(latest) else None
    return get_latest_checkpoint(checkpoints, remote=False)


def hub_weights_repo(args: argparse.Namespace) -> str | None:
    """The Hub repo whose weights a launch starts from, or ``None`` when it starts from no such weights.

    A model named ``hf-hub:<repo>`` takes its architecture and its starting weights from the
    repo. A launch that continues from a checkpoint does not start from them: the checkpoint
    replaces every weight of the model (see :func:`resume_checkpoint`).

    Args:
        args: Upstream's parsed arguments (see :func:`validate_argv`).
    """
    if not args.model.startswith(HUB_MODEL_PREFIX) or resume_checkpoint(args):
        return None
    return args.model.removeprefix(HUB_MODEL_PREFIX)


def hub_cache_dir(args: argparse.Namespace) -> str:
    """The Hugging Face cache a launch reads: upstream's ``--cache-dir``, else the client's own."""
    from huggingface_hub import constants

    # Expanded as the client's download expands it: a member can hold `cache_dir: ~/...`, which no shell expands.
    return os.path.expanduser(args.cache_dir) if args.cache_dir else constants.HF_HUB_CACHE


def check_starting_weights(args: argparse.Namespace) -> None:
    """Refuse a launch whose model is a Hub repo when the weights of the repo cannot be read.

    For ``hf-hub:<repo>`` upstream's factory reads the architecture from the repo's config, then
    asks for the weights file, and whatever goes wrong with that it logs a warning and returns
    the model as it was initialised. The run then trains from random weights under the name of
    a fine-tuning, and ends with status 0. It takes little: a Hugging Face cache that holds the
    config of the repo and not its weights file, on a node without network. A model named by
    architecture and tag stops by itself in that state.

    The weights are asked for here first, with the factory's own call, so that what it finds is
    what the run will load: it reads the cache where the Hub is switched off
    (``HF_HUB_OFFLINE=1``) and downloads the file otherwise, as the launch would a moment later.
    A run meant to start from random weights names its architecture, or a ``local-dir:`` folder
    that holds a config alone.

    Args:
        args: Upstream's parsed arguments (see :func:`validate_argv`).

    Raises:
        FileNotFoundError: if the run starts from the weights of a Hub repo
            (see :func:`hub_weights_repo`) and they are not to be had.
    """
    repo = hub_weights_repo(args)
    if repo is None:
        return

    from open_clip.pretrained import download_pretrained_from_hf

    try:
        download_pretrained_from_hf(repo, cache_dir=args.cache_dir)
    # Whatever it raises, as the factory catches it: each such error is a run from random weights.
    except Exception as error:
        from planktonzilla.dataset_import.source_backup import hub_error_text, quotes_a_credential

        # The client's words on one line, without the query of a signed address or a credential they may quote.
        refusal = FileNotFoundError(
            f"The starting weights of {args.model} cannot be read ({hub_error_text(error)}). open_clip would only "
            "warn of it and train the model from random weights, under the name of this run. Where the Hub cannot be "
            "reached (HF_HUB_OFFLINE=1, a compute node) the weights have to be in the Hugging Face cache "
            f"({hub_cache_dir(args)}) before the launch: docs/REPRODUCING_THE_PAPER.md, «The starting weights», has "
            "the commands. A run meant to start from random weights names its architecture instead of a Hub repo, or "
            "a local-dir: folder that holds a config alone."
        )
        # An error that quotes a credential is not kept as the cause: a traceback prints the cause in its own words.
        raise refusal from (None if quotes_a_credential(error) else error)


def cached_hub_weights(repo: str, cache_dir: str | None) -> str | None:
    """The weights file of a Hub repo in the Hugging Face cache, or ``None`` when it is not there.

    Asked of the cache alone, for a dry run: nothing is downloaded. The two names are the ones
    upstream asks the Hub for, in its order.

    Args:
        repo: ``<user or organisation>/<name>``.
        cache_dir: The cache of the run (upstream's ``--cache-dir``); ``None`` for the client's default.

    Raises:
        OSError: if the cache holds the repo and cannot be read.
    """
    from huggingface_hub import try_to_load_from_cache
    from open_clip.constants import HF_SAFE_WEIGHTS_NAME, HF_WEIGHTS_NAME

    for name in (HF_SAFE_WEIGHTS_NAME, HF_WEIGHTS_NAME):
        try:
            # The download of a launch expands «~» in the directory; this lookup takes it as it is given.
            found = try_to_load_from_cache(repo, name, cache_dir=os.path.expanduser(cache_dir) if cache_dir else None)
        # The client refuses a name no repo can have: there is no such repo in any cache.
        except ValueError:
            return None
        # Anything but a path is a file that is not there, or one known not to exist in the repo.
        if isinstance(found, str):
            return found
    return None


def describe_dry_run(cfg: DictConfig, argv: list[str], args: argparse.Namespace) -> list[str]:
    """What a dry run prints: the upstream command, and what a launch on this machine would meet.

    The global batch of the launch; for each check a launch is refused by, the refusal; and for
    a model that starts from the weights of a Hub repo, whether they are in the cache. That last
    one is no verdict: a launch downloads them where it can, which a dry run must not.

    Args:
        cfg: The composed config.
        argv: The upstream arguments it renders to (see :func:`build_argv`).
        args: Those arguments as upstream parses them (see :func:`validate_argv`).
    """
    # Quoted for a shell: pasted as it is, a bare shard pattern would be expanded by bash.
    lines = [shlex.join(["python", "-m", "planktonzilla.clip_train.main", *argv])]
    try:
        lines.append(f"Global batch: {check_global_batch_size(cfg.global_batch_size, args):,}.")
    except ValueError as refusal:
        lines.append(f"Not launched as it is: {refusal}")
    try:
        check_tensorboard(args)
    except ValueError as refusal:
        lines.append(f"Not launched as it is: {refusal}")

    repo = hub_weights_repo(args)
    if repo is not None:
        try:
            found = cached_hub_weights(repo, args.cache_dir)
        # A shared cache that someone else filled, say: said in a line, as the launch says it in its refusal.
        except OSError as unreadable:
            lines.append(f"Starting weights: the Hugging Face cache ({hub_cache_dir(args)}) cannot be read ({unreadable}).")
        else:
            lines.append(
                f"Starting weights: {found}"
                if found
                else f"Starting weights: those of {args.model} are not in the Hugging Face cache ({hub_cache_dir(args)}). "
                "A launch downloads them, and is refused where it cannot (HF_HUB_OFFLINE=1)."
            )
    return lines


def main(overrides: list[str] | None = None) -> int:
    """Compose the Hydra config, render it to upstream argv, and launch pretraining.

    With ``dry_run=true``, prints the upstream command instead, and what a launch on this
    machine would meet (see :func:`describe_dry_run`): nothing is loaded, downloaded or written.

    Args:
        overrides: Hydra overrides; the command line's when ``None``.

    Returns:
        The exit status. 0; 1 when upstream refused to start the run (see
        ``planktonzilla.clip_train.main.main``); 2 when the launch is refused here, the reason
        being on standard error: shards that are not all there, a configuration that does not
        render to upstream's arguments, a global batch that is not ``global_batch_size``,
        TensorBoard asked for and not installed, or a Hub model whose starting weights cannot
        be read.
    """
    overrides = list(sys.argv[1:]) if overrides is None else list(overrides)

    with initialize_config_dir(version_base="1.3", config_dir=CONFIG_DIR, job_name="train_clip"):
        cfg = compose(config_name=CONFIG_NAME, overrides=overrides)

    try:
        resolve_shards(cfg)
        argv = build_argv(cfg)
        args = validate_argv(argv)
        if not cfg.dry_run:
            check_global_batch_size(cfg.global_batch_size, args)
            check_tensorboard(args)
            # Last: where the Hub can be reached, this one downloads what the launch needs.
            check_starting_weights(args)
    except (FileNotFoundError, ValueError) as refusal:
        # Every process of the launch says it: one line each, where 64 tracebacks would bury the reason.
        print(f"error: {refusal}", file=sys.stderr)
        return 2

    if cfg.dry_run:
        print("\n".join(describe_dry_run(cfg, argv, args)))
        return 0

    log.info(f"Launching open_clip_train with: {' '.join(argv)}")

    from planktonzilla.clip_train.main import main as clip_main

    return 1 if clip_main(argv) else 0


if __name__ == "__main__":
    sys.exit(main())
