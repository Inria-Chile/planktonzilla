"""
(c) Inria

Reading a checkpoint back into the model that wrote it, when the two do not use the same names for the weights.

transformers saves some models under the names their weights had in an older release. Since 5.9 a ViT calls a layer
``layers.0.attention.q_proj`` that is still ``encoder.layer.0.attention.attention.query`` in its checkpoints, and BEiT,
Swin, SegFormer and, since 5.18, DINOv2 do the same. ``from_pretrained`` translates these names, ``load_state_dict``
does not. ``Trainer`` uses the second to load the best checkpoint at the end of a run: it skipped the names the model
does not have and logged a warning, so that a ViT trained in full ended with the head of its best checkpoint and the
transformer blocks of its last step.

This module can go when ``Trainer`` translates the names itself, in every version of transformers that
``pyproject.toml`` allows: https://github.com/huggingface/transformers/pull/48822. With a ``Trainer`` that does, it
finds nothing to translate.
"""

import torch
import transformers


def translate_saved_names(model: torch.nn.Module) -> None:
    """Make `model.load_state_dict` read what `model.save_pretrained` writes, as `Trainer` takes for granted.

    Models that are not of transformers are left alone: `Trainer` saves them under the names they have.
    """
    if isinstance(model, transformers.PreTrainedModel):
        model.register_load_state_dict_pre_hook(_translate)


def _translate(model, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
    """Replace the weights in `state_dict` whose names `model` does not have by what `from_pretrained` makes of them.

    `load_state_dict` calls this before it reads `state_dict`. It still reports a weight that is missing or unexpected,
    and still refuses one of another shape.
    """
    unknown = state_dict.keys() - model.state_dict(prefix=prefix).keys()
    if not unknown:
        return

    # `from_pretrained` logs what does not fit the class of the model, and a cosine head does not: it would be reported
    # as partly unexpected and partly made up, when it is neither.
    verbosity = transformers.logging.get_verbosity()
    transformers.logging.set_verbosity_error()
    try:
        read, report = type(model).from_pretrained(
            None,
            config=model.config,
            state_dict={name.removeprefix(prefix): weight for name, weight in state_dict.items()},
            # Exact for the weights of any run. The default is the dtype the config names, which may round them.
            dtype=torch.float32,
            ignore_mismatched_sizes=True,
            output_loading_info=True,
        )
    finally:
        transformers.logging.set_verbosity(verbosity)

    # Without the weights it made up for those it did not find.
    weights = {name: weight for name, weight in read.state_dict().items() if name not in report["missing_keys"]}
    # What it had no use for is passed on under its new name, for `load_state_dict` to report or to refuse.
    weights |= {name: torch.empty(0) for name in report["unexpected_keys"]}
    weights |= {name: torch.empty(shape) for name, shape, _ in report["mismatched_keys"]}
    for name in unknown:
        del state_dict[name]
    for name, weight in weights.items():
        state_dict.setdefault(prefix + name, weight)
