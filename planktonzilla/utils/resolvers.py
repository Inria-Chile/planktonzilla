"""
(c) Inria

OmegaConf resolver definitions for planktonzilla.

Importing this module is the single side-effect that registers all
custom OmegaConf resolvers.  Both entry-point modules (``train.py`` and
``import_dataset.py``) import this module explicitly so that resolvers
are available before Hydra composes any config.

Each registration call is guarded by ``try/except ValueError: pass`` because
``OmegaConf.register_new_resolver`` raises ``ValueError`` on a duplicate name.
Tolerating that lets the module be re-imported (e.g. by both entry points, or
across test runs in one process) without crashing on the already-registered
resolver, while keeping registration idempotent.
"""

import os

from omegaconf import OmegaConf


def strip_yaml_suffix(s: str) -> str:
    """Strip a single trailing ``.yaml`` suffix from ``s``; pass-through otherwise.

    Replaces the prior ``eval`` OmegaConf resolver (CONCERNS #7 RCE vector).
    Used by ``configs/experiment/*.yaml`` to derive bare names from
    ``${hydra:runtime.choices.<group>}`` which arrive with the ``.yaml`` suffix.
    """
    if s.endswith(".yaml"):
        return s[:-5]
    return s


def nonempty_env(name: str, default: str) -> str:
    """The value of the environment variable ``name``; ``default`` when it is unset or empty.

    ``oc.env`` gives the empty string for a variable that is set to nothing, and a
    directory name built from it is ``""`` or starts at the root of the file system.
    ``pz_paper`` reads ``PZ_PAPER_ROOT`` and ``PZ_PAPER_DATA`` as unset in that case
    (``planktonzilla/paper/cli.py``); the presets that find the same directories
    (``configs/dataset/planktonzilla_paper.yaml``, ``configs/clip_pretrain/paper.yaml``)
    use this resolver, so that the command that writes the data and the run that reads
    it name one place.
    """
    return os.environ.get(name) or default


for _name, _resolver in (("strip_yaml_suffix", strip_yaml_suffix), ("nonempty_env", nonempty_env)):
    try:
        OmegaConf.register_new_resolver(_name, _resolver)
    except ValueError:
        pass  # registered by an earlier import of this module
