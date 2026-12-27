"""
(c) Inria

What the paper fixes: the published artefacts it is computed from, the protocol's parameters
and the names it prints.

Everything a reproduction has to agree on lives here, so that the statistics, the figures, the
experimental datasets and the evaluation read one definition each:

- the revision of the published dataset (:data:`DATASET_REVISION`);
- the fifteen sources of Table 1, in the order and under the names the paper prints
  (:data:`SOURCES`);
- the experimental protocol of section 3.1 (:data:`HELD_OUT_DATASETS`, the split fractions,
  :data:`SIMPLESHOT_SEEDS`, :data:`ZERO_SHOT_PROMPT`);
- the eight models of Tables 2, 3 and 7 (:data:`MODELS`).

The numbers the paper *reports* are in :mod:`planktonzilla.paper.reference`, apart from these on
purpose: they are what a reproduction is compared with, never what it is computed from.
"""

from dataclasses import dataclass

from planktonzilla.planktonzilla_dataset.constants import (
    DATASET_IMPORT_CONFIGS,
    DEFAULT_PLANKTONZILLA_DATASET_REPO_ID,
    TAXONOMY_RANKS,
)

ARXIV_ID = "2606.00080"
PAPER_TITLE = "Planktonzilla: Multimodal dataset and models for understanding plankton ecosystems"
PAPER_URL = f"https://arxiv.org/abs/{ARXIV_ID}"

# ── The published dataset ────────────────────────────────────────────────────────────────────
DATASET_REPO_ID = DEFAULT_PLANKTONZILLA_DATASET_REPO_ID

# The commit of the Hub repo the reproduction reads. A branch name would let the numbers move
# under a rerun: `main` is rewritten by every push, and KI-33 (utils/KNOWN_ISSUES.md) records a
# re-sync that will change labels, lineages and the plankton flag of a quarter of the images.
#
# It is the head of `main` on 2026-12-26. The data files have not changed since the repo's
# history was squashed on 2026-06-15 (every later commit touches the card, the licence or the
# plots), but that squash removed the revision the paper itself was computed from on 2026-05-22,
# so this is the closest published state, not the paper's own. docs/REPRODUCING_THE_PAPER.md
# lists what differs.
DATASET_REVISION = "7fd542ef9fc99e6e850bed06bbd8884f43192347"

RANKS = TAXONOMY_RANKS
RANK_NAMES = tuple(rank.lower() for rank in RANKS)


@dataclass(frozen=True)
class Source:
    """One constituent dataset, as the paper presents it.

    Attributes:
        key: Its value in the ``dataset`` column of the composite.
        name: Its name in Table 1 and Table 8.
        short_name: Its name on the axes of Figure 2.
        map_name: Its name in the legend of Figure 1.
        instrument: The imaging system Table 1 gives it.
        host: The platform Table 8 names as its origin.
    """

    key: str
    name: str
    short_name: str
    map_name: str
    instrument: str
    host: str

    @property
    def import_config(self) -> str:
        """Stem of its ``configs/dataset_import/<stem>.yaml``, which holds its licence and URL."""
        return DATASET_IMPORT_CONFIGS[self.key]


# Table 1's rows, top to bottom (the paper orders them by number of samples).
SOURCES: tuple[Source, ...] = (
    Source("global_uvp5", "GlobalUVP5Net", "Global UVP5", "GlobalUVP5Net", "UVP5", "SEANOE"),
    Source("whoi", "WHOI-plankton", "WHOI-plankton", "WHOI-plankton", "IFCB", "GitHub"),
    Source("jedioceans", "JEDI System / OCEANS_CPICS", "JediOceans CPICS", "JediOceans CPICS", "CPICS", "JAMSTEC"),
    Source("zooscan", "ZooScanNet", "ZooScanNet", "ZooScanNet", "ZooScan", "SEANOE"),
    Source("zoocamnet", "ZooCAMNet", "ZooCAMNet", "ZooCAMNet", "ZooCAM", "SEANOE"),
    Source("uvp6net", "UVP6Net", "UVP6Net", "UVP6Net", "UVP6", "SEANOE"),
    Source("isiisnet", "ISIISNet", "ISIISNet", "ISIISNet", "ISIIS", "SEANOE"),
    Source("planktoscope", "PlanktoScope", "PlanktoScope", "PlanktoScope", "PlanktonScope", "SEANOE"),
    Source("flowcamnet", "FlowCAMNet", "FlowCAMNet", "FlowCAMNet", "FlowCAM", "SEANOE"),
    Source("medplanktonset", "MedPlanktonSet", "MedPlanktonSet", "MedPlanktonSet", "IFCB", "Zenodo"),
    Source("syke_ifcb_2022", "SykeIFCB2022", "SykeIFCB2022", "SykeIFCB2022", "IFCB", "B2SHARE"),
    Source("planktonset1.0", "PlanktonSet 1.0", "PlanktonSet 1.0", "PlanktonSet 1.0", "ISIIS-2", "NOAA NCEI"),
    Source("sykezooscan2024", "SykeZoosCan2024", "SykeZoosCan2024", "SykeZoosCan2024", "ZooScan", "FairData"),
    Source("zoolake", "Zoolake", "Zoolake", "Zoolake", "DSPC", "EAWAG OpenData"),
    Source("lensless", "Lensless", "Lensless", "Lensless", "Lensless Microscope", "IBM Box"),
)
SOURCE_KEYS: tuple[str, ...] = tuple(source.key for source in SOURCES)
SOURCE_BY_KEY: dict[str, Source] = {source.key: source for source in SOURCES}

# ── Section 3.1: the experimental protocol ───────────────────────────────────────────────────
# "we first exclude four datasets (GlobalUVP5, PlanktoScope, PlanktonSet1.0, and SYKE-IFCB-2022),
# reserving them for the external evaluation setting."
HELD_OUT_DATASETS: tuple[str, ...] = ("global_uvp5", "planktoscope", "planktonset1.0", "syke_ifcb_2022")

# "partitioned into training (60%), validation (20%), and testing (20%) sets". The seed and the
# floor below which a class of a source stays whole in training are those of the script the
# published models' data came from (gen_planktonzilla_only_plankton.py).
SPLIT_SEED = 42
VALIDATION_FRACTION = 0.2
TEST_FRACTION = 0.2
MIN_CLASS_FREQUENCY = 5

# Names of the splits of the experimental dataset.
SPLIT_TRAIN = "train"
SPLIT_VALIDATION = "validation"
SPLIT_TEST = "test"
SPLIT_HOLDOUT = "holdout"  # Appendix C / Table 7: every plankton sample of the four held-out sources.
SPLIT_HOLDOUT_UNSEEN = "holdout_unseen"  # Table 3: its samples whose class no training sample has.
IN_DOMAIN_SPLITS = (SPLIT_TRAIN, SPLIT_VALIDATION, SPLIT_TEST)

# The split of DATASET_REVISION as this package computes it: what `pz_paper splits` must give
# again. `sha256` is planktonzilla.paper.splits.digest() of the manifest; it covers the class
# names and the split, class and position of every one of the 3,748,889 plankton rows that have
# a lineage. The assignment goes through the random streams of NumPy and of `datasets`, so the
# versions it was computed with are recorded: a different digest under other versions means one
# of those streams changed, not that the data did.
REFERENCE_SPLIT: dict = {
    "revision": DATASET_REVISION,
    "sha256": "81ee619ce0d25f55b8549876684da3df43c78d07ecd607730533be9800d6265b",
    "samples": {"train": 1_754_438, "validation": 584_789, "test": 584_793, "holdout": 824_869, "holdout_unseen": 111_490},
    "classes": {
        "all": 597,
        "in_domain": 381,
        "train": 381,
        "validation": 356,
        "test": 356,
        "holdout": 379,
        "holdout_unseen": 216,
    },
    "versions": {"numpy": "2.5.5", "datasets": "5.2.0"},
}

# "all one-shot and five-shot results are reported as the average Macro-F1 score across five
# random seeds" — the five of notebooks/01. Metrics_paper.ipynb (benchmark_simpleshot).
SIMPLESHOT_SEEDS: tuple[int, ...] = (0, 7, 25, 42, 100)
SIMPLESHOT_SHOTS: tuple[int, ...] = (1, 5)

# The prompt the published zero-shot results were computed with (same notebook, the cell that
# writes "<model>_with_promp_test_results.npz"); `{label}` is the lineage, ranks joined by a space.
ZERO_SHOT_PROMPT = "a photo of a {label}"


@dataclass(frozen=True)
class PaperModel:
    """One row of Tables 2, 3 and 7.

    Attributes:
        key: Short name used on the command line and in result files.
        label: The row label the paper prints.
        backbone: ``ViT-B/16`` or ``ViT-L/14``.
        kind: ``clip`` (image and text towers, evaluated zero- and few-shot) or ``classifier``
            (the supervised ViT with a linear head).
        source: What to load. For ``clip`` an ``open_clip`` model name, here always an
            ``hf-hub:`` id. For ``classifier`` the experiment that trains it
            (``pz_train experiment=<source>``): the paper's supervised checkpoints are not
            published, so evaluating one starts with training it.
        trained_on_planktonzilla: False for the two foundation models used as baselines.
    """

    key: str
    label: str
    backbone: str
    kind: str
    source: str
    trained_on_planktonzilla: bool


MODELS: tuple[PaperModel, ...] = (
    PaperModel("bioclip", "ViT-B/16 (BioCLIP)", "ViT-B/16", "clip", "hf-hub:imageomics/bioclip", False),
    PaperModel(
        "pz-vit-b-16-bioclip",
        "ViT-B/16 (BioCLIP + Planktonzilla-17M)",
        "ViT-B/16",
        "clip",
        "hf-hub:project-oceania/CLIP-ViT-B-16.bioclip-pt.planktonzilla-pt",
        True,
    ),
    PaperModel(
        "pz-vit-b-16-openai",
        "ViT-B/16 (OpenAI + Planktonzilla-17M)",
        "ViT-B/16",
        "clip",
        "hf-hub:project-oceania/CLIP-ViT-B-16.openai-pt.planktonzilla-pt",
        True,
    ),
    PaperModel(
        "supervised-vit-b-16",
        "ViT-B/16 supervised classifier (OpenAI + Planktonzilla-17M)",
        "ViT-B/16",
        "classifier",
        "paper_supervised_vit_b16",
        True,
    ),
    PaperModel("bioclip2", "ViT-L/14 (BioCLIP2)", "ViT-L/14", "clip", "hf-hub:imageomics/bioclip-2", False),
    PaperModel(
        "pz-vit-l-14-bioclip2",
        "ViT-L/14 (BioCLIP2 + Planktonzilla-17M)",
        "ViT-L/14",
        "clip",
        "hf-hub:project-oceania/CLIP-ViT-L-14.bioclip2-pt.planktonzilla-pt",
        True,
    ),
    PaperModel(
        "pz-vit-l-14-laion2b",
        "ViT-L/14 (LAION-2B + Planktonzilla-17M)",
        "ViT-L/14",
        "clip",
        "hf-hub:project-oceania/CLIP-ViT-L-14.laion2b-pt.planktonzilla-pt",
        True,
    ),
    PaperModel(
        "supervised-vit-l-14",
        "ViT-L/14 supervised classifier (LAION-2B + Planktonzilla-17M)",
        "ViT-L/14",
        "classifier",
        "paper_supervised_vit_l14",
        True,
    ),
)
MODEL_BY_KEY: dict[str, PaperModel] = {model.key: model for model in MODELS}
CLIP_MODEL_KEYS: tuple[str, ...] = tuple(model.key for model in MODELS if model.kind == "clip")
CLASSIFIER_MODEL_KEYS: tuple[str, ...] = tuple(model.key for model in MODELS if model.kind == "classifier")
BASELINE_MODEL_KEYS: tuple[str, ...] = tuple(
    model.key for model in MODELS if model.kind == "clip" and not model.trained_on_planktonzilla
)
