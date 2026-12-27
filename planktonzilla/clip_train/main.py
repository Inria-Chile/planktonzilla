"""
(c) Inria

Overrides:
    open_clip_train.main entry point — thin pre-launch hook wrapper.

Why:
    See planktonzilla/clip_train/__init__.py module docstring.
    Nothing in open_clip_train/* needs to be re-implemented; we delegate to the
    upstream PyPI package's open_clip_train.main verbatim. The wrapper exists to
    install the two planktonzilla overrides (the validation metric and the
    training transform) before invoking the upstream argparse + train loop, and
    to turn upstream's refusal to start a run into a failing exit status.

Remove when:
    Same condition as the parent subpackage docstring.
"""

from __future__ import annotations

import sys


def _setup_planktonzilla_env() -> None:
    """Apply planktonzilla-specific pre-launch env adjustments.

    ``PLANKTONZILLA_TF32=1`` sets ``torch.backends.cuda.matmul.allow_tf32``. It changes
    nothing on this path today: upstream ``open_clip_train.main`` sets the same switch
    itself (with ``cudnn.benchmark``) whenever CUDA is available, so a CLIP pretraining
    on GPUs always runs with TF32 matmuls, whatever the variable says. The variable is
    kept as the counterpart of ``cfg.tf32`` in ``planktonzilla.train``, for an upstream
    that would stop doing it.

    Importing torch at function scope keeps module import time minimal
    when this module is used purely as a passthrough.
    """
    import os

    if os.environ.get("PLANKTONZILLA_TF32", "").lower() in {"1", "true", "yes"}:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True


def _patch_upstream() -> None:
    """Inject planktonzilla overrides into the open_clip / open_clip_train namespaces.

    Must run before upstream_main is called so that:
    - open_clip.transform.image_transform → our version (trivial_augment support).
      image_transform_v2 calls image_transform by name in open_clip.transform's
      module scope, so patching there is enough to cover create_model_and_transforms.
    - open_clip_train.main.evaluate / open_clip_train.train.evaluate → our version
      (classification metrics instead of retrieval R@k).
    """
    import open_clip.transform as _oc_transform
    import open_clip_train.main as _ocm
    import open_clip_train.train as _oct

    from planktonzilla.clip_train.train import evaluate

    _oct.evaluate = evaluate
    _ocm.evaluate = evaluate  # already imported at module level in _ocm, patch in place

    from planktonzilla.open_clip_ext.transform import image_transform

    _oc_transform.image_transform = image_transform


def main(args: list[str] | None = None) -> int | None:
    """Thin wrapper around open_clip_train.main from the installed PyPI package.

    Sets up planktonzilla-specific env (per ``_setup_planktonzilla_env``) and
    injects planktonzilla overrides (per ``_patch_upstream``) before delegating
    to ``open_clip_train.main.main``. All open_clip_train CLI flags are unchanged.

    Args:
        args: Optional CLI args list. When None, upstream parses sys.argv
            (the normal CLI / SLURM invocation pattern used by
            scripts/train_clip.sh).

    Returns:
        What upstream returns: ``None`` once the run is over, ``-1`` when it refused to
        start one — the run directory already exists and ``--resume latest`` was not
        given, or its remote-sync options cannot work. Upstream only prints a line then,
        so a caller that drops the value reports a job that trained nothing as a success.
    """
    _setup_planktonzilla_env()
    _patch_upstream()
    # Import at call time (not at module load) so `python -m planktonzilla.clip_train.main --help`
    # doesn't pay the full open_clip_train import cost just to print usage.
    from open_clip_train.main import main as upstream_main

    return upstream_main(args)


if __name__ == "__main__":
    # Only rank 0 checks the run directory, and the other ranks go on without it: its failing
    # status is what lets torchrun stop them.
    sys.exit(1 if main() else 0)
