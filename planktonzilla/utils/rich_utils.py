"""
(c) Inria

Rich-based helpers for pretty-printing the Hydra config tree, enforcing run tags, and
rendering docstrings as Markdown in the terminal.
"""

import sys
from pathlib import Path
from typing import Any

import rich
import rich.markdown
import rich.syntax
import rich.tree
import yaml
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict
from omegaconf._utils import get_omega_conf_dumper

# from pytorch_lightning.utilities import rank_zero_only
from rich.prompt import Prompt

from planktonzilla.utils.logger import get_pylogger

log = get_pylogger(__name__)

# What the config tree shows in place of a credential that is set. One fixed text, so
# that it tells nothing of the value: not its length, not how it starts.
HIDDEN_CREDENTIAL = "<set, not shown>"


def _names_a_credential(key: Any) -> bool:
    """Whether a configuration keeps a credential under ``key``: ``token``, or a key ending in ``_token``.

    The whole key, lower-cased, and not the word anywhere in it: ``hf_token`` and
    ``hub_token`` hold a secret, while ``include_tokens_per_second``, ``tokenizer`` and
    ``max_new_tokens`` are ordinary settings, which the tree must go on showing.
    """
    name = str(key).lower()
    return name == "token" or name.endswith("_token")


def _hide_credentials(content: Any) -> bool:
    """Replace every credential that is set in ``content`` by :data:`HIDDEN_CREDENTIAL`, at any depth.

    ``content`` is a plain container, the copy ``OmegaConf.to_container`` made of a part
    of the configuration: it is changed in place, and the configuration is not touched.
    A credential that is null stays null. That none is set is worth seeing, and gives
    nothing away.

    Returns:
        Whether anything was replaced.
    """
    hidden = False
    if isinstance(content, dict):
        for key, value in content.items():
            if not _names_a_credential(key):
                hidden = _hide_credentials(value) or hidden
            elif value is not None:
                content[key] = HIDDEN_CREDENTIAL
                hidden = True
    elif isinstance(content, list):
        for value in content:
            hidden = _hide_credentials(value) or hidden
    return hidden


def _field_content(field: Any, value: Any, resolve: bool) -> str:
    """The text of one top-level field of the config tree, with no credential in it.

    The text is the one the tree always had, a group as ``OmegaConf.to_yaml`` renders it
    and anything else as ``str`` does, except for the value of a credential that is set.

    Args:
        field: The key of the field.
        value: ``cfg[field]``.
        resolve: Whether the references of a group are resolved.
    """
    if _names_a_credential(field):
        return str(value) if value is None else HIDDEN_CREDENTIAL

    if isinstance(value, DictConfig):
        # OmegaConf.to_yaml in its two steps, a plain container and then the dumper
        # to_yaml itself uses, with its options, and the credentials hidden in between:
        # the text is the one to_yaml gave, less the credentials. to_yaml on the hidden
        # copy would not do. It makes a config of the copy again, which reads a resolved
        # text holding "${" as a reference and fails on one that is not a valid
        # reference, where the tree has always printed such a text as it is.
        shown = OmegaConf.to_container(value, resolve=resolve, enum_to_str=True)
        _hide_credentials(shown)
        return yaml.dump(
            shown,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
            Dumper=get_omega_conf_dumper(),
        )

    if isinstance(value, ListConfig):
        # str() shows the items of a list as they are written, whatever `resolve` says,
        # so nothing is resolved for the copy either.
        shown = OmegaConf.to_container(value, resolve=False)
        if _hide_credentials(shown):
            return str(shown)

    return str(value)


# @rank_zero_only
def print_config_tree(
    cfg: DictConfig,
    resolve: bool = False,
    save_to_file: bool = False,
) -> None:
    """Print a DictConfig as a Rich tree, with fields ordered alphabetically by key.

    A value under a key that names a credential (``token``, or a key ending in
    ``_token``, whatever its case) is never rendered, at any depth: the tree reads
    ``null`` where none is set and :data:`HIDDEN_CREDENTIAL` where one is, on the terminal
    and in the file alike. ``extras`` prints this tree resolved for every command that
    runs under ``task_wrapper``, and resolved, ``hf_token: ${oc.env:HF_TOKEN, null}`` is
    the token itself, in two places people paste into an issue or hand to a colleague.
    Without ``resolve`` a reference under such a key is hidden too: unresolved it is
    text of the configuration, which can hold a literal. ``cfg`` is not modified.

    Args:
        cfg (DictConfig): Configuration composed by Hydra.
        resolve (bool, optional): Whether to resolve interpolated reference fields of the DictConfig.
        save_to_file (bool, optional): Whether to also export the tree to ``config_tree.log`` in
            ``cfg.paths.output_dir``.
    """

    style = "dim"
    tree = rich.tree.Tree("CONFIG", style=style, guide_style=style)

    queue = []

    # add fields to queue in sorted (alphabetical) order
    for field in sorted(cfg.keys()):
        (
            queue.append(field)
            if field in cfg
            else log.warning(f"Field '{field}' not found in config. Skipping '{field}' config printing...")
        )

    # add any remaining fields not already queued (defensive; sorted pass above covers all keys)
    for field in cfg:
        if field not in queue:
            queue.append(field)

    # generate config tree from queue
    for field in queue:
        branch = tree.add(field, style=style, guide_style=style)

        branch.add(rich.syntax.Syntax(_field_content(field, cfg[field], resolve), "yaml"))

    # print config tree
    rich.print(tree)

    # save config tree to file
    if save_to_file:
        with open(Path(cfg.paths.output_dir, "config_tree.log"), "w") as file:
            rich.print(tree, file=file)


# @rank_zero_only
def enforce_tags(cfg: DictConfig, save_to_file: bool = False) -> None:
    """Prompts user to input tags from command line if no tags are provided in config."""

    if not cfg.get("tags"):
        if "id" in HydraConfig().cfg.hydra.job:
            raise ValueError("Specify tags before launching a multirun!")

        log.warning("No tags provided in config. Prompting user to input tags...")
        tags = Prompt.ask("Enter a list of comma separated tags", default="dev")
        tags = [t.strip() for t in tags.split(",") if t != ""]

        with open_dict(cfg):
            cfg.tags = tags

        log.info(f"Tags: {cfg.tags}")

    if save_to_file:
        with open(Path(cfg.paths.output_dir, "tags.log"), "w") as file:
            rich.print(cfg.tags, file=file)


# @rank_zero_only
def print_docstr_as_markdown(instance: Any) -> None:
    """Render ``instance``'s class name and dedented docstring as Markdown to the terminal."""

    def trim(docstring):
        """Code based on https://peps.python.org/pep-0257/#handling-docstring-indentation"""
        if not docstring:
            return ""
        # Convert tabs to spaces (following the normal Python rules)
        # and split into a list of lines:
        lines = docstring.expandtabs().splitlines()
        # Determine minimum indentation (first line doesn't count):
        indent = sys.maxsize
        for line in lines[1:]:
            stripped = line.lstrip()
            if stripped:
                indent = min(indent, len(line) - len(stripped))
        # Remove indentation (first line is special):
        trimmed = [lines[0].strip()]
        if indent < sys.maxsize:
            trimmed = trimmed + [line[indent:].rstrip() for line in lines[1:]]
        # Strip off trailing and leading blank lines:
        while trimmed and not trimmed[-1]:
            trimmed.pop()
        while trimmed and not trimmed[0]:
            trimmed.pop(0)
        # Return a single string:
        return "\n".join(trimmed)

    rich.print(rich.markdown.Markdown(f"# {instance.__class__.__name__}\n\n" + trim(instance.__doc__)))


if __name__ == "__main__":
    from hydra import compose, initialize

    with initialize(version_base="1.3", config_path="../../configs"):
        cfg = compose(config_name="train.yaml", return_hydra_config=False, overrides=[])
        print_config_tree(cfg, resolve=False, save_to_file=False)
