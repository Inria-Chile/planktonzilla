"""
(c) Inria

CLIP-backed image classifier compatible with the Hugging Face `Trainer`.

Defines `ClipClassifier`, which adapts an `open_clip` visual encoder into an HF
image classifier by attaching a linear classification head, dispatching between a
ViT visual tower and a timm trunk. All `open_clip` access goes through the
`planktonzilla.open_clip_ext` seam.
"""

import torch.nn as nn
from transformers.modeling_outputs import ImageClassifierOutput

from planktonzilla import open_clip_ext

# How open_clip names a model that comes with its weights: a Hub repo, or a local folder in the
# same layout. It ignores `pretrained` for these names.
SCHEMA_PREFIXES = ("hf-hub:", "local-dir:")


class ClipClassifier(nn.Module):
    """An `open_clip` visual encoder wrapped with a linear classification head.

    Adapts a CLIP visual tower into an HF-compatible image classifier. The
    backbone is built through the `open_clip_ext` seam and dispatched on its
    visual-tower kind:

    - **ViT path**: the visual tower's projection (`proj`) is dropped and the
        tower is composed with a fresh `nn.Linear` head as an `nn.Sequential`.
    - **timm path**: the timm trunk is extracted from the open_clip wrapper and
        its `head` is replaced with a fresh `nn.Linear`; the trunk is stored
        directly as the model.

    `forward` returns an `ImageClassifierOutput` so the module plugs into the HF
    `Trainer` (with the project's `compute_loss_func` losses computing the loss).
    """

    def __init__(
        self,
        name: str,
        pretrained: str,
        *,
        repo_path: str | None = None,
        num_features: int,
        num_labels: int,
        id2label: dict | None = None,
        label2id: dict | None = None,
    ):
        """Build the CLIP backbone and attach a `num_labels`-way linear head.

        Args:
            name: open_clip model name (e.g. `"ViT-B-16"`), or a model that comes with
                its weights: `"hf-hub:<org>/<repo>"`, `"local-dir:<folder>"`.
            pretrained: open_clip pretrained tag (e.g. `"openai"`); an `"openai"`
                tag forces QuickGELU to match the original CLIP weights (see the
                compat-shim comment below). Empty, beside an architecture name, it
                asks for random weights (tests, smoke runs).
            repo_path: Keyword-only. When given, the model is created from this
                local/remote repo path (`"local-dir:..."`, `"hf-hub:..."`) instead of
                the `(name, pretrained)` pair.
            num_features: Feature dimension feeding the linear head.
            num_labels: Number of output classes (linear head width).
            id2label: Optional label-id → name mapping, stored for downstream use.
            label2id: Optional name → label-id mapping, stored for downstream use.

        Raises:
            RuntimeError: If weights were asked for and could not be loaded, e.g. a
                folder that holds a config alone, or a Hub repo whose weights file is
                not in an offline cache. The message names the model.
        """
        super().__init__()

        # Compat shim: open-clip-torch >= 3.x dropped the implicit
        # "openai pretrained tag -> quick_gelu=True" default. The OpenAI CLIP
        # weights were trained with QuickGELU; loading them into the modern
        # GELU-default model produces NaN gradients (~0.44 max-abs activation
        # delta on ViT-B-16, fully empirically verified via SMOKE-01).
        # See planktonzilla/.planning/phases/03-cutover-smoke/03-02-FAIL-SUMMARY.md.
        extra_kwargs = {}
        if pretrained and "openai" in pretrained:
            extra_kwargs["force_quick_gelu"] = True

        # When a Hub repo or a folder has a config and no weights file, open_clip only logs a
        # warning and returns the architecture with random weights: the run would train from
        # those under the name of a pretrained model. So wherever weights are asked for, they
        # are required.
        if repo_path or pretrained or name.startswith(SCHEMA_PREFIXES):
            extra_kwargs["require_pretrained"] = True

        if repo_path:
            clip_model, _, _ = open_clip_ext.create_model_and_transforms(repo_path, **extra_kwargs)

        else:
            clip_model, _, _ = open_clip_ext.create_model_and_transforms(name, pretrained, **extra_kwargs)

        self.id2label = id2label
        self.label2id = label2id
        self.num_labels = num_labels

        self.name_or_path = name + pretrained

        # Work on a local before self.model assignment — visual_tower_kind() needs
        # a narrowed nn.Module type (nn.Module.__setattr__ widens to Tensor | Module).
        visual = clip_model.visual
        kind = open_clip_ext.visual_tower_kind(visual)
        if kind == "vit":
            visual.proj = None  # Delete the projection
            self.model = nn.Sequential(visual, nn.Linear(num_features, num_labels))
        else:
            # kind == "timm" — visual_tower_kind() raises TypeError on unknown,
            # so we don't need a fallback or default branch.
            visual = visual.trunk
            visual.head = nn.Linear(num_features, num_labels)
            self.model = visual

    @property
    def head(self) -> nn.Linear:
        """The linear classification head, whichever backbone dispatch built it.

        Exposed so callers can select the head by identity rather than by matching
        substrings against parameter names. On the ViT path the head is
        `nn.Sequential(visual, nn.Linear(...))[1]`, whose parameters are named
        `1.weight` / `1.bias` — neither contains "classifier" nor "head", so a
        name-based match silently selects nothing and freezes the head along with the
        backbone.

        This is a property, not an attribute, so it does not register a second
        submodule: `state_dict()` keys are unchanged and existing checkpoints keep
        loading.
        """
        if isinstance(self.model, nn.Sequential):
            return self.model[1]
        return self.model.head

    def set_head(self, module: nn.Module) -> None:
        """Replace the classification head in place, on whichever path built it.

        A plain method rather than a `head` property setter, because `nn.Module` overrides
        `__setattr__`: assigning a Module goes straight into `self._modules` and never
        reaches a property setter. `model.head = m` would therefore have registered a dead
        `head.*` entry in `state_dict()` while `.head` kept returning the original Linear —
        silently leaving the real head in place.

        Used by `planktonzilla.heads.replace_head_with_cosine` so the caller need not know
        which backbone dispatch ran.
        """
        if isinstance(self.model, nn.Sequential):
            self.model[1] = module
        else:
            self.model.head = module

    def forward(self, pixel_values, labels=None, output_attentions=None, output_hidden_states=None, return_dict=True):
        """Run the backbone and head, returning classification logits.

        Dispatches on the backbone built in `__init__`: the ViT path runs the
        visual tower then the linear head, while the timm path runs the trunk
        (which internally chains features → pooling → head). `labels` and
        `output_attentions` are accepted for HF `Trainer` call-signature
        compatibility but are not used here (loss is computed externally;
        attentions are not surfaced).

        Args:
            pixel_values: Batch of input images, shape `(B, C, H, W)`.
            labels: Unused; accepted for HF compatibility.
            output_attentions: Unused; accepted for HF compatibility.
            output_hidden_states: When true, also return the feature the head is
                applied to, shape `(B, num_features)`, as the one element of
                `hidden_states`. It is what the paper's t-SNE figure is drawn from
                (`planktonzilla.paper.inference.classifier_embed`). The `Trainer`
                never asks for it, so training and evaluation are unchanged.
            return_dict: When `False`, return the tuple
                `(None, logits, hidden_states, None)` instead of an
                `ImageClassifierOutput`.

        Returns:
            `ImageClassifierOutput` with `logits` of shape `(B, num_labels)`,
            `hidden_states` as described above (`None` unless asked for) and
            `loss`/`attentions` set to `None`; or the equivalent tuple when
            `return_dict` is `False`.
        """
        features = None
        if isinstance(self.model, nn.Sequential):
            features = self.model[0](pixel_values)
            logits = self.model[1](features)
        elif output_hidden_states:
            # timm-trunk path, split in two so the pooled pre-head feature can be returned:
            # `forward_head(..., pre_logits=True)` is the trunk's own forward minus its head.
            features = self.model.forward_head(self.model.forward_features(pixel_values), pre_logits=True)
            logits = self.model.head(features)
        else:
            # timm-trunk path: __init__ stripped the open_clip wrapper and stored
            # the timm trunk directly (with our nn.Linear head). The trunk's
            # __call__ chains forward_features -> pooling -> head, returning
            # logits of shape (B, num_labels). Surfaced by WIRE-02 once eva02
            # was un-skipped from SMOKE-05; the prior `self.model.trunk(...)`
            # referenced a wrapper that no longer exists.
            logits = self.model(pixel_values)

        hidden_states = (features,) if output_hidden_states else None

        if not return_dict:
            return (None, logits, hidden_states, None)

        return ImageClassifierOutput(
            loss=None,
            logits=logits,
            hidden_states=hidden_states,
            attentions=None,
        )
