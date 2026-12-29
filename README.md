<div align="center">
<img src="https://raw.githubusercontent.com/Inria-Chile/planktonzilla/main/docs/banner.jpg" width="100%" alt="planktonzilla banner"/><br/>

# 🪸 🦠 🪼 🦐 🦖 🐙 🫧 🌊<br/>`planktonzilla`

Multimodal deep learning framework, datasets, and models for plankton identification.

**Part of [Inria Challenge OcéanIA](https://oceania.inria.cl/).**

[![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?logo=python&logoColor=white&style=for-the-badge)](https://www.python.org)
[![CI](https://img.shields.io/github/actions/workflow/status/Inria-Chile/planktonzilla/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI)](https://github.com/Inria-Chile/planktonzilla/actions/workflows/ci.yml)
![Hugging Face Models](https://img.shields.io/badge/Hugging_Face-Models-FF9D00?logo=huggingface&logoColor=white&link=https://huggingface.co/project-oceania/models&style=for-the-badge)
![Hugging Face Datasets](https://img.shields.io/badge/Hugging_Face-Datasets-FF9D00?logo=huggingface&logoColor=white&link=https://huggingface.co/project-oceania/models&style=for-the-badge)
[![Hydra](https://img.shields.io/badge/Hydra-1.3-89b8cd?logo=hexo&logoColor=white&style=for-the-badge&label=Hydra)](https://hydra.cc/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json&style=for-the-badge&logo=uv)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&style=for-the-badge&logo=ruff)](https://github.com/astral-sh/ruff)
![Discord](https://img.shields.io/discord/956298015335927839?style=for-the-badge&logo=Discord&logoColor=white&color=%235865F2&link=https%3A%2F%2Fdiscord.gg%2FkksV2htk)
[![Paper DOI](https://img.shields.io/badge/DOI-10.48550/arXiv.2606.00080-FAB70C?style=for-the-badge&logo=doi)](https://doi.org/10.48550/arXiv.2606.00080)
[![License: MIT](https://img.shields.io/github/license/Inria-Chile/planktonzilla?style=for-the-badge)](LICENSE)

</div>

`planktonzilla` is a framework for managing datasets, training computer vision models, and evaluating performance on various plankton image identification tasks. Built on top of Hugging Face Transformers and Hydra for configuration management, it offers specialized tools for handling imbalanced plankton datasets and state-of-the-art imbalance learning loss functions.

## Online Resources

- `planktonzilla-17M` dataset: 17.4 million plankton images drawn from 15 source datasets (two more are in the build registry, awaiting their first publication), all standardized and preprocessed for deep learning applications: [`project-oceania/planktonzilla-17M`](https://huggingface.co/datasets/project-oceania/planktonzilla-17m). To explore how those source labels map onto one taxonomy, build the Sankey locally with [`pz_sankey`](#explore-the-label-space-sankey).
- Models trained on [`project-oceania/planktonzilla-17M`](https://huggingface.co/datasets/project-oceania/planktonzilla-17m):
  - [`project-oceania/CLIP-ViT-B-16.openai-pt.planktonzilla-pt`](https://huggingface.co/project-oceania/CLIP-ViT-B-16.openai-pt.planktonzilla-pt)
  - [`project-oceania/CLIP-ViT-B-16.bioclip-pt.planktonzilla-pt`](https://huggingface.co/project-oceania/CLIP-ViT-B-16.bioclip-pt.planktonzilla-pt)
  - [`project-oceania/CLIP-ViT-L-14.bioclip2-pt.planktonzilla-pt`](https://huggingface.co/project-oceania/CLIP-ViT-L-14.bioclip2-pt.planktonzilla-pt)
  - [`project-oceania/CLIP-ViT-L-14.laion2b-pt.planktonzilla-pt`](https://huggingface.co/project-oceania/CLIP-ViT-L-14.laion2b-pt.planktonzilla-pt)
- Planktonzilla Hugging Face Collection: <https://huggingface.co/collections/project-oceania/planktonzilla>
- Project OcéanIA project website: <https://oceania.inria.cl>.
- Project OcéanIA on Hugging Face Hub (more datasets, trained models, and demos): <https://huggingface.co/project-oceania>.

## Citation

If you use Planktonzilla in your research, please cite as:

> A. G. Contreras Montanares, L. Valenzuela, L. Martí, and N. Sanchez‑Pi, **Planktonzilla: Multimodal dataset and models
for understanding plankton ecosystems,** Inria Chile Research Center, Tech. Rep., May 2026,
doi: [10.48550/arXiv.2606.00080](https://doi.org/10.48550/arXiv.2606.00080), arXiv: 2606.00080 [cs.CV]. url: <https://arxiv.org/abs/2606.00080>

```bibtex
@techreport{contrerasmontanares:hal-05621003,
  title         = {Planktonzilla: {M}ultimodal dataset and models for understanding plankton ecosystems},
  author        = {Contreras Montanares, Alan Gerson and Valenzuela, Luis and Mart{\'i}, Luis and Sanchez-Pi, Nayat},
  year          = 2026,
  month         = {May},
  keywords      = {Explainable AI; XAI ; Plankton Classification ; CLIPS ; Multimodal Classification},
  eprinttype    = {arxiv},
  hal_id        = {hal-05621003},
  hal_version   = {v1},
  eprint        = {2606.00080},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2606.00080},
  doi           = {10.48550/arXiv.2606.00080},
  institution   = {Inria Chile Research Center},
}
```

## Reproduce the paper

Every table, figure and equation of the paper has a command, and so have its splits, training
recipes and evaluation. [`docs/REPRODUCING_THE_PAPER.md`](docs/REPRODUCING_THE_PAPER.md) walks through them,
with what each one needs and where the published dataset gives other numbers than the paper prints.

```bash
pz_paper stats         # counts of sections 2.1 and 2.2, Tables 1 and 8: no download (Table 4 with the metadata copy)
pz_paper diversity     # equations 1-5 and Figure 2: no download
pz_paper figure3       # the taxonomy tree: no download
pz_paper figure1       # the sampling map: reads the metadata of the dataset (0.25 GB)
pz_paper splits        # section 3.1: training, validation, test, hold-out, unseen classes
pz_paper materialize   # the images of those splits (reads 37 GB of the 91 GB, writes about 30 GB)
pz_paper export-clip   # the shards the contrastive runs train from

pz_train experiment=paper_supervised_vit_b16                              # Table 6, one of two runs (one GPU)
sbatch scripts/train_clip_paper.sh clip_pretrain=paper_vit_b16_openai     # Table 5, one of four runs (64 GPUs)

pz_paper evaluate --model clip    # features, predictions and scores of the six CLIP models
pz_paper evaluate --model supervised-vit-b-16 --checkpoint <output directory of its pz_train run>
pz_paper tables                   # Tables 2, 3 and 7 beside the paper's numbers
pz_paper figure4                  # the t-SNE map of the supervised ViT-B/16's features
```

## Load a pre-trained model

```python
from transformers import AutoModelForImageClassification, AutoImageProcessor
from PIL import Image

model_id = "project-oceania/<model-name>"  # see https://huggingface.co/project-oceania
processor = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForImageClassification.from_pretrained(model_id, trust_remote_code=True)

image = Image.open("plankton.jpg").convert("RGB")
inputs = processor(images=image, return_tensors="pt")
outputs = model(**inputs)
predicted_idx = outputs.logits.argmax(-1).item()
print(model.config.id2label[predicted_idx])
```

This also opens a model that was trained with `head_type=cosine`. Such a model is published with a linear head, which
predicts the same class as the cosine head for every image. The probabilities differ slightly from those of the training
run: the cosine head divides by the norm of the features of each image, the linear one by a constant, their mean norm.

The processor prepares an image as the training run did: it resizes it to the input size of the model, without keeping its
proportions, and normalises it with the statistics of the training dataset. The one difference is that it rounds the pixels
of the resized image to whole grey levels, which can change the class of an image that the model finds hard to tell. If the
base model is from timm, you can avoid this: give the processor `torchvision.transforms.functional.to_tensor(image)` instead
of `image`.

Models uploaded by an older version of `pz_train` do not have these settings, except `timm-eva02-large-m38m-ft-planktonzilla`
and the `zooscannet_*` and `whoi_*` models of `project-oceania`, which were corrected later. Without them,
`AutoImageProcessor` stops with an error or, if the base model is from timm, prepares images as for the base model. For such a
model, use the `transform` of its training dataset in `configs/dataset/` instead.

## Project Structure

```text
planktonzilla/                          # repo root
├── configs/                            # Hydra configuration tree (bundled into wheel)
│   ├── train.yaml                      # root config for pz_train
│   ├── train_clip.yaml                 # root config for pz_train_clip (contrastive CLIP training)
│   ├── import_dataset.yaml             # root config for pz_import_dataset
│   ├── planktonzilla.yaml              # root config for pz_planktonzilla (create or update)
│   ├── planktonzilla_paper.yaml        # the same, preset to the paper's fifteen sources and taxonomy table
│   ├── generate_planktonzilla.yaml     # deprecated; still owns the `datasets` registry
│   ├── backup_sources.yaml             # root config for pz_backup_sources (raw-source backup)
│   ├── update_planktonzilla.yaml       # deprecated root config for dataset update
│   ├── augmentation/                   # data augmentation strategies
│   ├── clip_pretrain/                  # open_clip training recipes (paper*.yaml: the paper's four runs)
│   ├── custom_loss/                    # imbalance-aware loss configs
│   ├── dataset/                        # dataset-specific configs
│   ├── dataset_import/                 # per-source import configs
│   ├── debug/                          # debug-run configs
│   ├── experiment/                     # composed experiment configs
│   ├── extras/                         # misc extras (e.g. print config tree)
│   ├── hparams_search/                 # hyperparameter-search configs
│   ├── hydra/                          # Hydra runtime (help/, launcher/ for the runs of a sweep)
│   ├── local/                          # machine-local overrides
│   ├── model/                          # model architecture configs
│   ├── paths/                          # path configs (PROJECT_ROOT etc.)
│   ├── peft/                           # LoRA / PEFT adapter configs
│   ├── tracking/                       # experiment tracking (W&B, MLflow, trackio)
│   ╰── training_arguments/             # HF TrainingArguments configs
├── planktonzilla/                      # main package
│   ├── train.py                        # pz_train entry point (HF Trainer pipeline)
│   ├── resume.py                       # resuming a run from one of its checkpoints
│   ├── dataset.py                      # DatasetWrapper: load/split/transform
│   ├── loss.py                         # imbalance-aware loss functions
│   ├── clip_model.py                   # ClipClassifier (open_clip encoder + head)
│   ├── dataset_import/                 # pz_import_dataset entry point + DatasetImporter subclasses
│   │   ├── raw_backup_pins.json        # the files of the raw-source backup that a build reads (repo, commit, sha256)
│   │   ╰── public_data/                # bundled source-dataset metadata
│   ├── clip_train/                     # contrastive CLIP training: hydra_main.py (pz_train_clip), main.py, train.py,
│   │                                   #   select.py (pz_select_clip_checkpoint), export.py (pz_export_clip)
│   ├── paper/                          # pz_paper: the statistics, figures, splits, evaluation and tables of the paper
│   │   ╰── data/                       # label counts of the pinned dataset revision, the paper's taxonomy table
│   ├── open_clip_ext/                  # forward-compat seam around open_clip factory/transform
│   │   ╰── model_configs/              # open_clip model JSON configs
│   ├── planktonzilla_dataset/          # builds the master composite dataset from external sources
│   │   ├── make_planktonzilla.py            # pz_planktonzilla — create or update (Hydra entry)
│   │   ├── generate_planktonzilla.py        # deprecated build entry; hosts the shared pipeline
│   │   ├── backup_sources.py                # pz_backup_sources — copy every source, unmodified, to the Hub
│   │   ├── gen_planktonzilla_only_plankton.py
│   │   ├── update_planktonzilla.py          # deprecated taxonomy re-sync (Hydra entry)
│   │   ├── save_planktonzilla_for_clip.py   # export to WebDataset for CLIP
│   │   ├── sankey.py                        # pz_sankey — live label-space Sankey (self-contained HTML)
│   │   ├── templates/sankey_flow.html       # the page pz_sankey fills in
│   │   ├── constants.py                     # shared constants
│   │   ├── planktonzilla_taxonomy.csv       # taxonomy mapping table
│   │   ╰── utils/                           # apply_taxonomy_curation.py, extract_*.py, KNOWN_ISSUES.md, RESOLVED_ISSUES.md
│   ╰── utils/                           # hydra.py, resolvers.py, logger.py, rich_utils.py
├── scripts/                            # train.sh, train_clip.sh, train_clip_paper.sh, push_dataset.sh (SLURM launchers)
├── notebooks/                          # exploratory analysis (metrics paper, sampling map)
├── docs/                               # REPRODUCING_THE_PAPER.md, design notes, banner + figures used by this README
├── .devcontainer/                      # CUDA 12.5 + cuDNN dev container
├── .github/workflows/ci.yml            # CI: lint · test · dependency-isolation guard
╰── tests/                              # pytest suite (mocks all network)
```

### Prerequisites

- Python 3.11-3.13
- [uv](https://docs.astral.sh/uv/getting-started/installation/) for dependency management
- CUDA-compatible GPU (recommended for training)

### Installation

```bash
# Clone the repository
git clone https://github.com/Inria-Chile/planktonzilla.git
cd planktonzilla

# Install dependencies (creates .venv automatically)
uv sync

# Install with development dependencies
uv sync --group dev

# Activate the virtual environment (optional — `uv run` works without it)
source .venv/bin/activate
```

`uv run <command>` runs any project script inside the project venv without needing
to activate it manually. If you prefer an activated shell, run
`source .venv/bin/activate`.

### Import a public dataset as a Hugging Face dataset

```bash
# Import ISIISNET dataset
uv run pz_import_dataset dataset_import=isiisnet

# Import other available datasets
uv run pz_import_dataset dataset_import=flowcamnet
uv run pz_import_dataset dataset_import=lensless
```

Every importable source has a config in `configs/dataset_import/` — pass its filename (without
the `.yaml`) as `dataset_import=`.

An import takes the source's raw files from the Hub backup of the sources when your account can
read it, and from the publisher otherwise: see
[Where the raw files come from](#where-the-raw-files-come-from). `raw_files_from` chooses for one
import:

```bash
# Import ISIISNET from its publisher only, and keep the result on disk
# (action=import runs the import; the default action only shows the dataset's Hub details)
uv run pz_import_dataset action=import dataset_import=isiisnet raw_files_from=origin dataset_import.push_to_hub=false
```

### Build the composite dataset

`planktonzilla-17M` is assembled from the imported sources by mapping each source's own labels
onto the shared taxonomy in `planktonzilla/planktonzilla_dataset/planktonzilla_taxonomy.csv`.
That table is curated by hand and, as of 2026-12-12, is ahead of the published dataset — see
[Curating the taxonomy table](#curating-the-taxonomy-table). One command creates or updates the
dataset (`configs/planktonzilla.yaml`):

```bash
uv run pz_planktonzilla
```

There is no mode switch. The run is described by three orthogonal parameters:

| Parameter | Meaning | Values |
| --- | --- | --- |
| `base` | where already-built rows come from | `null` · `hub` · `local` · a path |
| `sources` | which sources are rebuilt this run | `all` · `[]` · `[whoi]` |
| `sync_taxonomy` | re-apply the CSV to carried-over rows | `true` · `false` |

```bash
# Create the whole dataset from scratch (all 21 sources) — the default
uv run pz_planktonzilla

# The taxonomy CSV changed: re-sync every row, rebuild nothing
uv run pz_planktonzilla base=hub sources=[]

# Re-import one source and splice it into what is already there
uv run pz_planktonzilla base=local sources=[whoi] refresh=redownload

# Same, plus a taxonomy re-sync of everything else (sync_taxonomy defaults true)
uv run pz_planktonzilla base=local sources=[whoi,zooscan] refresh=redownload num_proc=8

# Pre-flight: resolve the plan and check it, touching nothing
uv run pz_planktonzilla base=hub sources=[whoi] dry_run=true

# Same, plus: can every file be fetched right now, from where this run would take it?
uv run pz_planktonzilla dry_run=true check_downloads=all

# Stamp a version on the build, and tag it on the Hub
uv run pz_planktonzilla version=1.4.0 push_to_hub=true
```

### Where the raw files come from

A build takes each source's raw files from one Hugging Face dataset repo,
[`project-oceania/raw-plankton-datasets`](https://huggingface.co/datasets/project-oceania/raw-plankton-datasets):
the copy of every source that [`pz_backup_sources`](#back-up-the-raw-sources) keeps, called *the
backup* below. Publishers' servers move, close and block clients, and a build that depends on all
of them fails when one does. The backup holds fixed bytes, so a build can be repeated from the same
inputs. A file the backup cannot serve is downloaded from its publisher instead, so a build also
works without the backup.

Three terms:

- The **pins** are the file `planktonzilla/dataset_import/raw_backup_pins.json`, committed in this
  repository. For every source they list each file of the backup with its size and sha256.
- The **revision** is the one commit of the backup repo that the pins name. Every file is read at
  that commit, so a later change to the backup changes no build until the pins are refreshed.
- The backup repo is **gated**: anyone can see it, but Hugging Face serves its files only to an
  account whose access request was approved.

A file is used only when its size and sha256 are the pinned ones, whether it was just fetched or
was already on disk.

#### Get access to the backup

1. Request access on the [repo page](https://huggingface.co/datasets/project-oceania/raw-plankton-datasets)
   with your Hugging Face account, and wait for the approval.
2. Give the build a token of that account:

```bash
hf auth login              # saves a login on this machine
# or, for one shell:
export HF_TOKEN=hf_...
```

`HF_TOKEN` takes precedence over a saved login, so a stale `HF_TOKEN` in the environment hides a
good login. A fine-grained token must itself be allowed to read gated repos. `pz_planktonzilla`, and
the deprecated `pz_generate_planktonzilla`, read the backup with the token they push with
(`hf_token`, which defaults to `HF_TOKEN`), cleaned the same way for the push as for the backup
(see below).

Give the token through `HF_TOKEN` or the saved login, not as `hf_token=hf_...` on the command line.
Hydra writes a run's command line to its output directory (`.hydra/overrides.yaml`, `hydra.yaml` and
`config.yaml`), and a token typed there is saved with it, in clear. A token from the environment is
not: Hydra's saved configuration holds the reference `${oc.env:HF_TOKEN, null}`, never its value.
`pz_import_dataset` (like `pz_train`) also prints its configuration, resolved, and saves it to
`<output_dir>/config_tree.log`. That tree shows no token, wherever it came from: a key that is
`token` or ends in `_token` reads `<set, not shown>` when it is set and `null` when it is not.

Without access, the default build still runs. Each file is downloaded from its publisher, and the
log says why (one line, wrapped here):

```
Could not fetch «isiisnet/113146.tar» of the backup project-oceania/raw-plankton-datasets@a154434e4a73:
the repo project-oceania/raw-plankton-datasets is gated and this request was not let in: request access at
https://huggingface.co/datasets/project-oceania/raw-plankton-datasets, then log in with that account
(`hf auth login`) or set HF_TOKEN. HF_TOKEN takes precedence over a saved login, and a
fine-grained token must itself be allowed to read gated repos. Taking it from its publisher
instead. Set raw_files_from=origin to skip the backup.
```

That warning appears once per quarter of an hour, not once per file: a refusal is remembered for
15 minutes, and a Hub that did not answer for 5. In between, the files go to their publishers with a
form of that message at `INFO` level that leaves out the hint to set `raw_files_from=origin` and says
instead that the Hub was not asked again (`… The Hub was not asked again: that answer is <age> old
and is trusted for another <time>. Taking it from its publisher instead.`). A build that started
without access therefore takes its remaining files from the backup once that account is granted
access, 15 minutes later at most.

A token is cleaned before the backup is asked with it, as the Hub client cleans one it finds
itself: line ends are removed, and blanks around it, so a `HF_TOKEN` read from a file that ends in a
newline works. A token that still cannot be sent as an HTTP header is a refusal like the one above,
remembered as long, and its warning says `the token in use cannot be sent as an HTTP header: check
HF_TOKEN, or hf_token, for stray characters`. No message of the backup route quotes the token
itself.

The same holds wherever a run hands its token to the Hub client: the push of `pz_planktonzilla`
and its version tag, the pre-flight's checks of `base` and of the push target, the pushes of the
deprecated `pz_generate_planktonzilla` and `pz_update_planktonzilla`, an importer's own push
(`pz_import_dataset ... dataset_import.push_to_hub=true`), `pz_backup_sources`, and the FREPJ
publishing helper (`python -m planktonzilla.planktonzilla_dataset.frepj_publish`). Each cleans the
token before it sends it, and a token of blanks only is no token. A message that reports a failed
Hub call (a pre-flight check, a push attempt about to be tried again, a source that could not be
backed up) gives the client's words without the token, without what follows `Bearer` or looks like
a Hub token, and without the query string of an address; for a token the HTTP layer refused it
gives the words above instead. An error that would end the run quoting a credential is replaced
by one that says what failed, in the client's words without the credential (`Pushing to «<repo>»
failed: ...`). Where the run raises an error of its own over the client's (a version tag that
failed, a push that ran out of attempts), that error is chained to the client's only when the
client's quotes no credential. In both cases a traceback prints nothing of a client's error that
quotes one.

The four Tara Pacific sources are where the fallback is expensive: without the backup they are
fetched from EcoTaxa with one request per vignette, 2.35 million in all (see
[The Tara Pacific sources have no archive](#the-tara-pacific-sources-have-no-archive)).

A file that a publisher serves during such a fallback is compared with its pin. A difference is a
warning (`The publisher now serves a file that is not the one the backup holds …`) and the import
goes on with the publisher's file: the resulting imagefolder may differ from one built from the
backup. Two kinds of file are not compared, because their publisher builds them on request and no
two downloads are the same bytes: the `planktonset1.0` archive from NCEI, and the Fairdata packages
of `sykezooscan2024` and `daplankton`.

#### Choose where the files come from: `raw_files_from`

| Value | What a source's raw files are |
| --- | --- |
| `backup` (the default) | the pinned copy in the backup; a file the backup cannot serve is downloaded from its publisher, with a warning, and so is a file the pins do not list |
| `backup_only` | the pinned copy in the backup, or an error naming the file; no importer sends a request to a publisher |
| `origin` | the publisher's files only, as if the backup did not exist; the Hub is not asked and the pins are not read |

The key lives in two places:

- **Per source**, as `raw_files_from` in the import config (`configs/dataset_import/default.yaml`
  sets `backup` for every source). It is spelled `dataset_import.raw_files_from` on the command line
  of `pz_import_dataset`, and inside `import_overrides` or a registry entry's `extra_overrides`. Not
  on the command line of `pz_planktonzilla` (or of the deprecated `pz_generate_planktonzilla`):
  there Hydra refuses `dataset_import.raw_files_from=<route>`, and the run refuses the
  `+dataset_import.raw_files_from=<route>` that Hydra then suggests, as it refuses any
  `+dataset_import.<key>=…`, before anything is built, with an error that names the two spellings a
  run reads.
- **On the command line of a build**, as a bare `raw_files_from` (default `null`: each source's own
  setting). This is the spelling the log messages use (`Set raw_files_from=origin to skip the
  backup`), and it wins over the per-source setting:
  - for `pz_planktonzilla` it applies to every source of the run, and wins over the registry's
    `extra_overrides` and over `import_overrides`. The plan then logs
    `Raw files from: <value> (for every source of this run)`;
  - for `pz_import_dataset` it applies to the one source being imported.

A file the pins do not list is not a failure of the backup, so it draws no warning. That is the case
of an archive added to a source's `download_uris` since the pins were last refreshed. The log says
it at `INFO` level, once per import:
`«<source>»: <url> is not in the backup pins (<repo>@<commit>): taking it from the publisher.` Under
`backup_only` the same file is an error.

Any other value than the three above is refused before anything is built. Inside `import_overrides`
or a registry entry's `extra_overrides` the key must carry its prefix
(`dataset_import.raw_files_from=origin`): a bare `raw_files_from=origin` there is refused, because a
run would not read it.

```bash
# Build from the publishers only: the backup is not asked
uv run pz_planktonzilla raw_files_from=origin

# Build from the backup only: stop with an error rather than download from a publisher
uv run pz_planktonzilla raw_files_from=backup_only

# One source, imported from the backup only and kept on disk
uv run pz_import_dataset action=import dataset_import=isiisnet raw_files_from=backup_only dataset_import.push_to_hub=false
```

Use `origin` when you have no access to the backup and do not want the attempt, or to check what the
publishers serve today. Use `backup_only` when the build must not depend on what a publisher serves
today: without access it stops at the first file, with the reason and the two other values to choose
from.

#### What it costs

- **Download volume.** A full default build downloads about 119 GB from the Hub (45 files of 20
  sources; the largest are `global_uvp5` at 37.8 GB, `jedioceans` at 23.0 GB and `whoi` at 16.9 GB).
  Hugging Face counts that against the download allowance of the account in use. When the allowance
  is used up the Hub refuses the files, the warning says so, and the default mode goes to the
  publishers.
- **No resume.** A backup file whose download was interrupted is fetched again from the start.
- **Disk.** Backup copies are kept apart from publisher downloads, under
  `<data_dir>/<importer class, lowercased>_raw_download/backup/`, one directory per file named after
  the first 16 characters of its sha256 (for example
  `<data_dir>/isiisnetdatasetimporter_raw_download/backup/<16 hex>/isiisnet/<file>`). The
  `global_uvp5` objects table is the exception: it is kept under `<data_dir>/global_uvp5_aux/backup/`.
  To keep the copies on another disk, make `…/backup/` (or a directory above it) a link or a mount
  point. A `<16 hex>` directory that is itself a symbolic link is never emptied: a pinned copy found
  through it is reused, but when its file has to be fetched (absent, or not the pinned file), the
  link is removed, with a warning, and the file is fetched into a directory of its own.
- **Reuse.** A copy on disk that matches its pin is used without any request to the Hub (the log
  says `Reusing the verified backup copy at <path>.`). It is hashed in full before every reuse, so a
  truncated or altered copy is fetched again and never imported. A publisher download that an earlier
  build left in `data_dir` is used the same way when it matches the pin, so an existing `data_dir`
  does not download those files a second time.
- **Removal.** A source declared `cleanup: true` in the registry (`isiisnet`, `whoi`, `flowcamnet`,
  `lensless`, `medplanktonset`, `uvp6net`, `zoocamnet`, `zooscan`) has its whole raw directory
  removed after its import, backup copies included; the other sources keep theirs. A copy of a file
  that the pins no longer name is removed the next time that source fetches from the backup.
- **`refresh=redownload` does not fetch a pinned file again.** A verified copy on disk is, by its
  checksum, the file a new download would give. The imagefolder is still removed and rebuilt, and a
  file the publisher serves (one the pins do not list, a fallback, everything under
  `raw_files_from=origin`) is still downloaded again. To re-import a source from its publisher, add
  `raw_files_from=origin`. Only a refresh of the pins makes builds read a newer backup
  (see [Back up the raw sources](#back-up-the-raw-sources)).

#### What does not come from the backup

- **`lensless`** is read from the copy bundled in this repository
  (`planktonzilla/dataset_import/public_data/lensless_dataset.zip`), under every value of
  `raw_files_from`.
- **A hand-downloaded archive** (`manual_download_local_file_names`, as the registry's
  `extra_overrides` set it) is used as it is. It shadows the backup, the mirrors and the URLs.
- **The metadata the importers ask for.** `raw_files_from` governs the raw files, not the
  metadata. Each importer extracts its own source's metadata (`planktonzilla/dataset_import/`,
  `metadata.py` and `metadata_sources/`): EcoTaxa exports, WHOI's IFCB dashboard, and tables
  published on Zenodo, figshare and other hosts, listed in each importer's `metadata_urls`. The
  result is kept in `<data_dir>/metadata/` with the answers cached in
  `<data_dir>/metadata_sources/`, so a later run asks nothing again; an interrupted extraction
  resumes. The table is extracted again when the imagefolder is rebuilt, and
  `refresh=redownload` also forgets the cached answers. The pre-flight probes the metadata URLs
  of a source whose table is still to be extracted, imagefolder or not.
  A request that fails stops the build: no source is written without metadata it records.
  `backup_only` does not stop these requests. `dataset_import.metadata_workers` bounds how many are
  in flight. A source whose imagefolder is reused but whose extraction reads its raw files
  downloads them again.

  The requests are counted by outcome (answered, not found, another status, transport error).
  The build ends with one line of those counts per source and saves them beside the dataset, in
  `<output_dir>.metadata_fetch_report.json`.

  That file reports on the dataset beside it, not on the last run. A source that a run rebuilds
  has the counts of that run, and no entry when it asked no service. A source carried over from
  a `base` keeps what the report beside that base says of it, so splicing one source into a
  dataset (`base=local sources=[whoi]`) or re-syncing its taxonomy (`base=local sources=[]`)
  leaves in the file the counts of every source the run does not rebuild. When the base brings
  no report (`base=hub`, or a directory with no readable report beside it), what the services
  answered for the rows carried over is not known: their sources are listed under
  `carried_over_without_counts`, whether or not they ask a service, until a run rebuilds or
  drops them. A dropped source leaves the file, and a file with nothing left to say is removed.
  A report that cannot be read or written costs a warning, and the run goes on. The two deprecated
  commands below keep the file up to date in the same way. With `output_dir='${data_dir}'` it lies
  beside the data folder, as `data.metadata_fetch_report.json` at the root of the repository, which
  git ignores.

### Pre-flight: would this run work?

A build takes hours, so the same command also answers whether it *could* succeed before
doing any of it. `dry_run=true` resolves the plan and checks its local prerequisites;
`check_downloads` adds the network ones:

| Value | What is probed |
| --- | --- |
| `none` | nothing (the default) — local checks only |
| `needed` | every file **this** run would fetch (sidecar inputs included), plus the Hub endpoints it would use |
| `all` | also the sources whose imagefolder is already built |

```bash
# Would a build work? Check every source where a build takes its files: the Hub backup by default
uv run pz_planktonzilla dry_run=true check_downloads=all

# Audit the publishers: is every source still downloadable from where it is published?
# The one to run on a schedule
uv run pz_planktonzilla dry_run=true check_downloads=all raw_files_from=origin

# Gate a REAL run: refuse to start if something it needs is unreachable
uv run pz_planktonzilla base=local sources=[whoi] refresh=redownload check_downloads=needed
```

The first two commands answer different questions, because the probes follow the route the run
takes ([`raw_files_from`](#where-the-raw-files-come-from)):

- **Without `raw_files_from`**, a file the backup holds is checked in the backup, and its publisher
  is not asked. A passing source says so:
  `[ok  ] download:isiisnet    1 target(s) reachable, 795.0 MB, all checked in the Hub backup project-oceania/raw-plankton-datasets@a154434e4a73`.
  This run says nothing about the publishers. If you ran `dry_run=true check_downloads=all` on a
  schedule to learn when a publisher moves an archive, add `raw_files_from=origin` to that job.
- **With `raw_files_from=origin`**, every source is probed at its publisher and the backup is not
  asked: the audit of the publishers.
- **When the backup is out of reach** (no access to the gated repo, the Hub unreachable), the
  default report says so once, in a first line named `backup`:
  `[WARN] backup               https://huggingface.co/datasets/project-oceania/raw-plankton-datasets — unavailable - <reason>; a real run takes the files of <N> source(s) from their publisher(s) instead: isiisnet, whoi, …`.
  It is a warning and blocks nothing, since a real run goes on without the backup. On a real run
  with `check_downloads=all` the line names only the sources that run fetches, and adds
  `; this run fetches nothing for <N> source(s) whose imagefolder it reuses: …`. Each source is
  then probed where that run would go, its publishers, and a publisher that fails there does block.
  A source left with nothing a probe can stand for would read
  `no publisher target to probe; see the backup check`, but no source of the registry is left so: a
  Tara Pacific source still has its EcoTaxa project endpoints probed, and its shards, whose
  replacement is one vault request per vignette, get no line of their own (see
  [The Tara Pacific sources have no archive](#the-tara-pacific-sources-have-no-archive)).
- **When the backup cannot serve one file** but its publisher can, that file is a warning:
  `<file address> — unavailable - <reason>; a real run takes this file from its publisher instead`.
  The source's `N target(s) reachable` counts that file once, at its publisher.
- **With `raw_files_from=backup_only`**, no publisher is probed: a file the backup cannot serve is
  a failure, as it would be for the run.

It reports one line per check and exits non-zero listing everything blocking, so it works
as a CI gate. A dry run builds nothing, so *every* failure it finds is fatal to it; a real
run is only stopped by a source it would actually fetch — an archive that is unreachable
for a source whose imagefolder is already on disk is reported loudly and lets the build
proceed. What it verifies:

- **Downloads** — for a file in the backup, one metadata request to the Hub, which confirms
  that the pinned revision holds a file of the pinned size, and of the pinned sha256 where the Hub
  discloses one (a file stored in LFS). The fetch itself checks the sha256 of every file. For a
  publisher URL, one `HEAD`, falling back to a one-byte ranged `GET` for the
  hosts that refuse `HEAD` (several of these do), reporting status, media type and size.
  Local sources are checked too: the bundled `lensless` zip and any hand-downloaded
  archive are opened, so a *truncated* one is caught here instead of hours later.
  A `403` or a dropped connection is reported as client filtering, with the manual-archive
  fallback spelled out; a `200` that returns HTML is flagged as the login wall it usually is.
  Where a run would go to the publisher (`raw_files_from=origin`, or a backup that cannot serve
  the package), `sykezooscan2024` and `daplankton` are checked through the Fairdata API
  **read-only** — the pre-flight never asks the service to package anything.
- **Sidecars** — inputs a source needs on *every* run outside its archive (FREPJ's three
  md5-pinned geodata tables and its committed site crosswalk), reported as `sidecars:<source>`:
  on disk with their pin, or *would be fetched* — the run obtains them itself (from the backup,
  and from figshare for a table the backup cannot serve), md5-verified,
  into `<data_dir>/frepj_tables` **before the first import**, so a source whose tables are
  missing counts as one this run fetches and is probed under `download:<source>` even when
  its imagefolder is already built. A verified table is never re-fetched (`refresh=redownload`
  included — delete the file to force it); a committed file that is gone is a blocking failure,
  since no run can repair a checkout.
- **Taxonomy CSV** — it exists, parses, has every lookup column (a missing rank silently
  builds that column blank), and has rows for each source being rebuilt.
- **`base`** — on disk, that the path really is a saved dataset, with its shards, row count
  and embedded version read from JSON rather than by loading it; on the Hub, that the repo
  is readable, distinguishing *gated* from *missing or invisible to this token*.
- **Push target** — that the token can write, and **that `version=` is not already a tag**.
  Today that collision only surfaces *after* the whole dataset has been uploaded.
- **Disk** — that the output and data directories are writable, with free space compared
  against the total download size the probes just measured (a build needs ~3× it).

Everything is side-effect free: nothing is downloaded, no dataset is written, nothing is
POSTed. The only write is a zero-byte file created and removed to test a directory.

### Versioning a build

`version=` (default `null`, unversioned) is applied in two places:

- **Embedded in the saved artifact** as `DatasetInfo.version`, so a copy on disk or pulled from
  the Hub knows which version it is. This needs the `x.y.z` form `datasets.utils.Version`
  accepts — note it *normalises*, so `2026.08.01` becomes `2026.8.1`.
- **Pushed as a git tag** on the Hub repo, after a successful push. Hub tags are free-form, so
  any non-empty string works.

A version that isn't `x.y.z` is therefore still a valid Hub tag but can't be embedded; the run
says so rather than dropping it silently. `version_strict=true` rejects anything non-embeddable.
The version is validated before any build work, so a malformed one fails in seconds rather than
after hours.

Tagging happens only after the push succeeds, so a tag always points at data that exists. An
existing tag is an error by default — re-tagging silently would make a version name point at
different data; `version_overwrite=true` moves it deliberately. If the push succeeds but tagging
fails, the error says so explicitly: the upload is done, don't re-run the build.

Source names are the `name` field of the `datasets` entries (`whoi`, `zooscan`,
`planktonset1.0`, `global_uvp5`) — *not* the `configs/dataset_import/` stems
(`whoi-plankton`, `zooscannet`, …). Passing a stem by mistake is rejected with the name to
use instead.

**The output holds exactly one contribution per source** — freshly built for the sources in
`sources`, carried over from `base` for the rest — concatenated in the `datasets` declaration
order. Reassembling in registry order rather than appending rebuilt rows at the end is what
makes an incremental run row-for-row identical to a from-scratch one, which
`tests/test_make_planktonzilla_splice.py` asserts directly.

A per-source refresh needs `refresh=redownload` (or `rebuild`) to do anything: a non-empty
imagefolder short-circuits the import, and every `_prepare_imagefolder` except Lensless *merges*
into the existing tree, so without it a "refresh" could only add files, never drop ones deleted
upstream. `refresh=redownload` rebuilds the imagefolder from the files the build reads: a file pinned
in the backup is the same bytes on every download and is not fetched again, so add
`raw_files_from=origin` to re-import what the publisher serves today (see
[What it costs](#what-it-costs)).

Two guards worth knowing, both of which stop a run before it does any I/O:

- A **partial** rebuild (`sources` a strict subset) with `base=null` refuses to overwrite an
  existing `output_dir`, because `save_to_disk` replaces a dataset directory silently — a
  forgotten `base=` would swap the 17M-row artifact for a fragment and report success. Use
  `base=local`, a fresh `output_dir=`, or `allow_partial_overwrite=true`.
- A base whose columns diverge from the consolidated schema is a hard error, because
  `concatenate_datasets` null-fills a missing column instead of raising.

> The published dataset and the models trained on it are frozen artifacts. These commands are
> reproduction tooling — changing what they emit means republishing, not patching. The taxonomy
> table they read is not frozen: it is curated by hand, and since the team's manual curation of
> 2026-12-12 (KI-33) a build or a re-sync emits taxonomy values that differ from the published
> ones (see [Curating the taxonomy table](#curating-the-taxonomy-table)).

### Back up the raw sources

`pz_backup_sources` copies the files of every source in the `datasets` registry, **unmodified**,
into one Hugging Face dataset repo: `project-oceania/raw-plankton-datasets` by default. That repo is where a
build takes its raw files from ([Where the raw files come from](#where-the-raw-files-come-from)), so
a build no longer depends on every publisher's server staying up. It composes each source's
importer from the same configuration as `pz_planktonzilla`, `extra_overrides` included, so it copies
what a build downloads from the publishers, obtained the same way:

```bash
pz_backup_sources dry_run=true                 # probe what it would download; uploads nothing
pz_backup_sources                              # back up all 21 sources
pz_backup_sources 'sources=[zoolake,frepj]'    # only these; sources backed up before stay listed
pz_backup_sources push_to_hub=false            # stage the files, card and manifest locally only
pz_backup_sources 'sources=[]' update_pins=true  # copy nothing: refresh the pins that builds read
```

**It always copies from the publishers, never from the backup itself.** Its importers are built with
`raw_files_from=origin` whatever the configuration says, and a run given another value
(`raw_files_from=backup`, `raw_files_from=backup_only`) is refused before it starts. A backup copied
from itself would only confirm what it already holds. A run whose command line sets an importer's
setting as `+dataset_import.<key>=<value>` is refused before it starts too: no importer reads that
node, and the error names its keys (the first three, and how many more). Such a setting goes,
spelled `dataset_import.<key>=<value>`, inside `import_overrides=[...]` for every source, or inside
a registry entry's `extra_overrides` for that source.

The repo holds one folder per source, named after its registry `name`; a `README.md` card whose
table gives every source's provenance, license and citation; and a `manifest.json` listing every
file with its size, sha256 and origin. A run merges its sources into the `manifest.json` it finds on
the Hub, so one that is there and is not a JSON object (not valid JSON, or a hand edit that left
something else), or whose `sources` is not one, stops the run before anything is uploaded.
`project-oceania/raw-plankton-datasets` is public and gated. A repo that this command creates is created
public (`push_as_private=false`); gating is a setting made on the Hub, and the run reports it
without changing it.

- **Downloads** are kept byte for byte under the server's file name, resumed where the server
  allows it, and checked against the declared size. A file that a build downloaded *from its
  publisher* into `data_dir` is staged from there (hard-linked where possible) rather than fetched
  again, so run it with the build's `data_dir`. An archive that a default build took from the backup
  is not such a file: the build keeps it apart (under `…_raw_download/backup/`), this command never
  looks there, and the publisher is asked again.
- **WHOI's metadata files** are kept beside its archives: the dashboard's export table, the MVCO
  daily temperature table, and every bin's `.hdr` packed into `mvco_headers.tar`. A build reads them
  from the backup and asks the publisher only for what the backup does not cover.
- **Hand-downloaded archives** (`extra_overrides`), **Fairdata packages** and FREPJ's **sidecar
  tables** are copied as the build obtains them. Mirrors (`archive_mirrors`) are skipped: they are
  copies of what is being backed up.
- **lensless** is the exception: its original, on IBM Box, has no programmatic download, so the copy
  bundled in this repository is backed up, and the card says it is not the original.
- **The Tara Pacific sources** have no archive: EcoTaxa serves each image as a file of its own. Their
  folders hold every vignette the EcoTaxa manifests name, unmodified, in tar shards whose member
  names are the vault paths, plus the manifests themselves (planktonzilla's TSV of the EcoTaxa API
  records, labelled as such). A vignette the vault does not serve fails the source, unless the
  importer's `ecotaxa_max_missing_images` tolerates it; then it is listed in `missing-vignettes.txt`.
  Manifests and vignettes that a build left in `data_dir` are reused. After a default build those
  are the backup's own bytes: packing them again gives the same shards, and nothing is uploaded. To
  copy such a source from EcoTaxa itself again, add `refresh=redownload`: the manifests are paged
  from EcoTaxa again and no vignette is taken from the imagefolder, so every one is fetched from the
  vault (the dry run says
  `vignettes: every one fetched from the vault (refresh=redownload takes none from the imagefolder)`).
  The manifests are paged into the build's own `data_dir`: when one comes back other than it was,
  the imagefolder the build laid out from the old one is removed, with a warning, and the next build
  lays it out again from the manifests on disk.

Each source is uploaded in commits of its own. A file the Hub already holds with the same content is
not uploaded again, so a re-run uploads only the files that changed, and a source that fails does
not stop the others. A source whose importer names no file to copy fails (`no file to back up`), and
its folder on the Hub is left as it is.

**The pins follow a backup run by hand.** A build does not follow the backup repo's branch: it reads
the files named in the pins (`planktonzilla/dataset_import/raw_backup_pins.json`: the repo, one
commit, each file's size and sha256). A run that changes the backup therefore changes no build until
the pins are refreshed and committed.

- **The report.** Every run that pushes logs the commit the repo is at. When no source failed, it
  then says whether the committed pins still describe it: `The backup pins (<path>) are current: …`,
  or a warning,
  `The backup pins (<path>) are STALE: <what differs>. Builds keep reading what those pins name
  until they are refreshed: …`. Pins are current when they name the same repo and the same files
  for every source. The commit itself may differ, because a commit that only touches the card
  changes no file.
- **`update_pins=true` writes them**, derived from the manifest the run uploaded and the commit that
  followed. `pz_backup_sources 'sources=[]' update_pins=true` copies nothing and pins what the Hub
  holds. It still needs write access to the repo, and it commits the card when the one it renders
  differs from the Hub's. Before it writes, it logs at `WARNING`, source by source and file by file,
  what the new pins change for a build (files that appeared, vanished, or have another size, sha256,
  route or origin), and for each such source whether this run backed it up itself or took its record
  from the manifest on the Hub; pins written where there were none are said at `INFO`. The run ends
  with
  `Wrote the backup pins to <path>: <N> file(s) of <M> source(s) in <repo> at commit <commit>. Commit
  the file for builds to read this state of the backup.` Commit the rewritten file: builds read it
  from the package.
- **`pins_path`** names the pins file to compare with and to write. The default (`null`) is the
  packaged file that every default build reads. Give a path for a backup kept in another repo (a
  path that is a directory is refused before the run starts), and refresh its pins with
  `repo_id=<repo>` as well: the report prints the command with both. An import selects that file
  with `pz_import_dataset ... dataset_import.backup_pins=<path>`, and a build with
  `pz_planktonzilla 'import_overrides=["dataset_import.backup_pins=<path>"]'`, quoted as shown: on a
  build's own command line Hydra refuses `dataset_import.backup_pins=<path>`, and the run refuses
  the `+dataset_import.backup_pins=<path>` that Hydra then suggests.
- **The guards.** Every default build trusts the pins: pins without a source stop its build, and
  pins that name files the commit does not hold send builds back to the publishers. So
  `update_pins=true` refuses to write:
  - with `dry_run=true` or `push_to_hub=false`: such a run makes no commit to pin;
  - after a run in which a source failed: the repo may hold some of that source's files replaced
    while the manifest keeps its old record;
  - when no pins can be derived from the manifest (a record that does not list its files as this
    command writes them, as a hand edit on the Hub can leave it), or the pins file cannot be opened.
    Pins that open and cannot be parsed are replaced, with a warning that what this changes for a
    build could not be worked out;
  - when the repo, at the commit to be pinned, is not what the manifest describes. Every file is
    checked against one listing of the repo at that commit (its size, and its sha256 where the Hub
    discloses one). A file the listing shows without a sha256 (one kept in plain git, outside LFS)
    is downloaded at that commit and hashed, unless its staged copy vouches for it, and a download
    that fails refuses the write too. The error names the files that disagree;
  - for the packaged file, when the pins would name another repo, drop a source the committed pins
    describe, or keep such a source without any of its files: a build of that source would stop
    when its importer is created, or download everything from its publishers. Giving `pins_path`
    lifts these three refusals, since the file is then your own.

**A source backed up from a copy supplied by hand is not served to builds.** When a source's
importer is given a hand-downloaded archive (`manual_download_local_file_names`), that archive is what
the tool copies, in place of the publisher's download, and the manifest records it as made by hand
(route `manual`). A build finds a file of the backup by the address its publisher serves it at, and
such a copy has none. Pins derived from that state still name the source, so no guard refuses them,
but a default build of it downloads from the publisher again and `backup_only` refuses it. Every
comparison of the pins says so, after the line on how to refresh them:
`<N> file(s) of the backup are copies supplied by hand (<paths>), not downloads from a publisher. …`,
with the files that the pins compared (`The pins at <path> serve …`) still serve and a refresh
would give up. To have the backup serve the source, back it up from its publisher, without
`manual_download_local_file_names`.

**Do not point an `archive_mirrors` entry at the backup.** A mirror is downloaded anonymously, with
no token, and a gated repo refuses that request. `planktonset1.0`, the one source whose importer
accepts mirrors, reads its archive from the backup through `raw_files_from` like every other source,
ahead of any mirror and of NCEI (KI-30). `archive_mirrors` is for a copy kept at a public, ungated
address.

It needs write access to the target organization (`hf auth login`, or `HF_TOKEN`). Files are staged
under `staging_dir` (default `<data_dir>/raw_backup`), as hard links where possible; the Tara Pacific
vignettes the build did not import are fetched there, and `delete_after_upload=true` removes the
staged copies once the Hub holds them.

### Licensing and schema changes

Every image is stamped with its source's `license` / `license_url`
(see [Licensing](#licensing-of-the-composite-dataset)). A from-scratch build writes them
alongside the taxonomy, in the same pass — no extra sweep over the images.

Adding those columns to the *published* dataset changes its schema, so publish it onto its own
Hub branch rather than over the revision the paper and the released models are pinned to:

```bash
# Annotate the frozen data (and migrate `Temperature`, below), publish to a v1.1 branch
uv run pz_planktonzilla base=hub sources=[] sync_taxonomy=false \
  push_to_hub=true push_revision=v1.1 version=1.1.0
```

`sync_taxonomy=false` keeps the taxonomy as published: the taxonomy CSV is never read and every
published taxonomy/ID value is carried through untouched. Drop it only when you actually intend
to republish the taxonomy too.

The same holds for `custom_metadata` (added for v1.2): one JSON object per image holding what
only its source knows and no consolidated column covers (instrument, station, sampling gear, where
each value comes from, ...); the literal `{}` where there is nothing. A base that predates the column is
filled with `{}` on its next `pz_planktonzilla base=…` run (logged loudly), so that run too
belongs on a new `push_revision`, not over the frozen one.

The published column `Temperature` is named `water_temperature` in a build and holds water
temperature only; the WHOI instrument readings it held move to
`custom_metadata.instrument_temperature`. The column `Humidity`, which is the instrument's too, moves to
`custom_metadata.instrument_humidity`. A base that still has those columns is migrated when it is
loaded, so the command above does that as well as adding the license ones.

Metadata values are the ones each source recorded: nothing is range checked away, replaced or converted
to another unit or time zone. What is wrong with a row is said in the column `validation_issues`, a JSON
list of short messages (`[]` when there is none, never null). To filter out flagged rows:
`ds.filter(lambda issues: issues == "[]", input_columns=["validation_issues"])`. See KI-42 in
[`KNOWN_ISSUES.md`](planktonzilla/planktonzilla_dataset/utils/KNOWN_ISSUES.md).

`push_revision` targets a branch; `version` tags it. Tag the frozen state *first* so `v1.0`
keeps pointing at the original bytes:

```python
from huggingface_hub import HfApi
api = HfApi()
api.create_tag("project-oceania/planktonzilla-17M", tag="v1.0", revision="main", repo_type="dataset")
```

<details>
<summary>Deprecated: <code>pz_generate_planktonzilla</code> and <code>pz_update_planktonzilla</code></summary>

Both still work and build the dataset exactly as before, but are removed in the next minor release.
One thing is new: each brings the metadata fetch report beside its output up to date, as
`pz_planktonzilla` does, so that the file never describes a dataset the command has replaced:

```bash
uv run pz_generate_planktonzilla   # == uv run pz_planktonzilla
uv run pz_update_planktonzilla     # == uv run pz_planktonzilla base=hub sources=[] output_dir='${data_dir}'

# license-columns-only run, on the old command and the new one
uv run pz_update_planktonzilla sync_taxonomy=false
uv run pz_planktonzilla base=hub sources=[] sync_taxonomy=false output_dir='${data_dir}'
```

The `output_dir` override matters: `pz_update_planktonzilla` saved to the bare `data_dir`,
whereas `pz_planktonzilla` saves to `<data_dir>/planktonzilla-17M` (where
`pz_generate_planktonzilla` wrote, and where `base=local` reads back).

</details>

### Curating the taxonomy table

`planktonzilla_taxonomy.csv` is curated by hand: the project team corrects it in a spreadsheet,
and a maintainer applies the returned sheet to the table with `pz_apply_curation`, which
never adds, drops or reorders rows and refuses a sheet it would have to guess at. Its rules are
stated in its
[module docstring](planktonzilla/planktonzilla_dataset/utils/apply_taxonomy_curation.py). What
the team's manual curation of 2026-12-12 changed is recorded as
[KI-33](planktonzilla/planktonzilla_dataset/utils/KNOWN_ISSUES.md).

```bash
# Dry run (the default): report what the sheet would change, write nothing
uv run pz_apply_curation ../sheet.csv

# Apply it: rewrite the table in place and keep a cell-level change log
uv run pz_apply_curation ../sheet.csv --write --changes ../changes.tsv
```

`sheet.csv` is a UTF-8 CSV export of the sheet; the `.xlsx` workbook itself is read too (with
`openpyxl`, which is in the `dev` dependency group and is not a runtime dependency), and
`--worksheet` picks the sheet of a workbook that has several. Keep the sheet and the change log
outside the checkout, as above: neither belongs in the repository, and a workbook's properties
carry the name of whoever last saved it.

Besides the cells it changes, the summary of a run names each label the sheet moved all of its
own rows away from while rows outside the sheet still carry it, with the number of those rows.
The tool leaves them as they are, because the sheet does not say where they belong; they go
back to the team. Note them from that run: applied again to the written table, the same sheet
no longer reports them.

The table is pinned from several sides, so applying a sheet is only the first step. What
follows, in order (the waiver files, `AUTHORITY_VERIFICATION.md`, `KNOWN_ISSUES.md` and
`RESOLVED_ISSUES.md` sit next to the tool):

1. Refresh the authority snapshot with `uv run pz_verify_taxonomy --refresh-snapshot` (network:
   WoRMS, NCBI, Wikidata) and regenerate the findings with `uv run pz_verify_taxonomy --report`.
   Adjudicate the new ERROR findings in `AUTHORITY_WAIVERS.json` and delete the waivers that no
   longer match a finding; `AUTHORITY_VERIFICATION.md` describes the procedure and holds the
   report. `--report` rewrites the findings file only: the per-dataset table, the figure, the
   report itself, the pinned inventory test and the two dates of the waiver file are updated
   by hand, as the section "Re-running" of `AUTHORITY_VERIFICATION.md` lists.
2. Run `uv run pz_verify_labels --all` and adjudicate its findings the same way in
   `LABEL_CONSISTENCY_WAIVERS.json`.
3. Re-measure the numbers that the tests pin on the table, that `KNOWN_ISSUES.md` records and
   that the Sankey section below quotes. Record the curation in `KNOWN_ISSUES.md`, as KI-33
   records the one of 2026-12-12 and KI-34 the rows it left on labels its sheet abandoned, and
   move the entries it resolves to `RESOLVED_ISSUES.md`. Then run the test suite.
4. Separately, and only by a deliberate decision of the maintainers, re-sync the published
   dataset: `uv run pz_planktonzilla base=hub sources=[]`, pushed to a new `push_revision` as
   described under [Licensing and schema changes](#licensing-and-schema-changes). Then regenerate
   the Sankey counts with
   `uv run pz_sankey --dataset-repo project-oceania/planktonzilla-17M --save-samples samples.json`,
   which scans the Hub repository's default branch and so returns curated labels only once that
   branch serves the re-synced data.

**The published dataset keeps the pre-curation taxonomy until a build that took its taxonomy
from the curated table is pushed to the Hub.** For the curation of 2026-12-12, no such build has
been pushed.

Step 4 is not the only command that re-syncs. A `pz_planktonzilla` run with a `base` re-reads
the taxonomy of every row it carries over, because `sync_taxonomy` defaults to `true`, and the
rows it rebuilds always take the current table. A run that only lands a pending source
(`base=hub sources=[...]`) therefore brings the curation to all fifteen published sources as
well, and pushing it (`push_to_hub=true`; the default is `false`) publishes it. With
`sync_taxonomy=false`, the same run mixes the two tables instead: the rebuilt source takes the
curated values while the carried rows keep the published ones, so one `proposed_label` can end
up under two class names. A build records which table it used: the plan prints the table's
path and sha256, and the saved dataset keeps them in `DatasetInfo.description`
(`dataset_info.json`), with the rows the table was applied to. Nothing checks it, and
`push_to_hub` does not carry the line to the Hub
([KI-33](planktonzilla/planktonzilla_dataset/utils/KNOWN_ISSUES.md)).

The same holds for FREPJ-Z, published on its own as `project-oceania/planktonzilla-frepj` and
built from the table before the curation, which changed 189 of its 229 rows. Checked against the
curated table, that build fails the VAL-02 hard gate of `frepj_validate.py` (Overlap & Fidelity:
58 of 229 classes consistent), while a build from the curated table passes it. FREPJ-Z has to be
rebuilt from the curated table and validated again before it enters the composite with v1.2.

### Explore the label space (Sankey)

`pz_sankey` writes one self-contained HTML file — no server, no CDN, no build step — that
follows every source label from the dataset that produced it, through `root_class`, and down
the Linnaean ranks:

```text
Source dataset → root_class → Domain → Kingdom → Phylum → Class → Order → Family → Genus → Species
```

Rows whose `root_class` is not `living` have no lineage, so their `proposed_label` sits at the
**Domain** column and the ribbon ends there. Living ribbons also stop at the deepest rank the
taxonomy actually fills, so nothing drains into a fictitious "blank" node. Where a row leaves a
rank blank *above* a filled one — as of 2026-12-12 the taxonomy table has such rows, see
[KI-36](planktonzilla/planktonzilla_dataset/utils/KNOWN_ISSUES.md) — the ribbon skips that column
and continues at the next filled rank.

```bash
# Defaults: bundled taxonomy CSV + ./samples.json if present
uv run pz_sankey

# Explicit counts and output, opened when done
uv run pz_sankey --samples-json samples.json --out flow.html --open

# No image counts: ribbons are weighted by label mappings instead
uv run pz_sankey --no-samples

# Rescan the published dataset for fresh per-class counts and cache them (no image is read)
uv run pz_sankey --dataset-repo project-oceania/planktonzilla-17M --save-samples samples.json

# The same for one commit of the dataset, which is then the version the page reports
uv run pz_sankey --dataset-repo project-oceania/planktonzilla-17M \
    --revision 7fd542ef9fc99e6e850bed06bbd8884f43192347 --save-samples samples.json

# Name a different dataset on the page, with its version pinned instead of read from the Hub
uv run pz_sankey --dataset-name org/plankton-9K --dataset-version v1.2

# Fully offline: no font/logo fetch and no Hub lookup
uv run pz_sankey --no-assets
```

The `samples.json` committed at the repository root is a scan of the published dataset, so its
counts are keyed by the labels that dataset carries: those of the taxonomy before the team's
manual curation of 2026-12-12
([KI-33](planktonzilla/planktonzilla_dataset/utils/KNOWN_ISSUES.md)). Run against the curated
table, the default command therefore skips 76 of the file's 1,135 count entries (302,182 of
17,404,047 images, 1.74%) with a warning, because no row has their `proposed_label` and
`root_class` any more, and the images of a class the curation relabelled are not counted under
its new label. Another 61 entries (272,638 images, 1.57%) are still drawn, but under their
pre-curation label and with the lineage that label has in another dataset, because no row of
their own dataset has that label and `root_class` any more. That lasts until the
published dataset is re-synced (see
[Curating the taxonomy table](#curating-the-taxonomy-table)) and the counts are regenerated from
it with the rescan command above; in the meantime `--no-samples` draws the curated mapping on
its own.

The page names the dataset it describes, links it back to the Hub, and stamps its own
provenance — dataset version, revision and the UTC build time — so a downloaded copy still says
which data it came from and when.

Everything in the page recomputes in the browser: show or hide any column, pick the dimension
that colours the ribbons, drag the **merge threshold** slider to pool small classes into a grey
*Other* node per column, click any node to focus on that branch, and search for a taxon. Flow
is conserved at every node on every change.

Whatever view is on screen exports three ways: **SVG** and **PNG** (both carrying the embedded
Inria typefaces, so they travel), and **Mermaid** — a `.mmd` file of `sankey-beta` source with
the same nodes, links and weights as text, ready to paste into any Markdown that renders
Mermaid. Names that would collide there (each column's pooled *Other*, a taxon a rank reuses)
are qualified by column, since Mermaid identifies a node by the string it prints.

### Train a model

```bash
# Basic training with default configuration
uv run pz_train

# Train with specific dataset and model
uv run pz_train dataset=isiisnet model=resnet18

# Use specialized loss for imbalanced data
uv run pz_train dataset=isiisnet model=resnet50 custom_loss=focal

# Train a LoRA adapter and a new head on a frozen ViT. The checkpoints hold those two alone, the Hub gets a whole model
uv run pz_train dataset=isiisnet model=vit-base peft=vit-base

# Override training parameters
uv run pz_train dataset=isiisnet model=resnet18 training_arguments.num_train_epochs=10 training_arguments.learning_rate=1e-4

# Resume a run that stopped: its own overrides again, and one of its checkpoints
uv run pz_train dataset=isiisnet model=resnet18 resume_from_ckpt_path=logs/train/runs/2026-06-01_09-30-00_local/checkpoint-5000
```

A resumed run goes on from the step of the checkpoint, and from that point of the learning-rate schedule,
in a run directory of its own. Leave the directory of the first run where it is: the best checkpoint of
the two runs can be in it, and is loaded at the end.

The checkpoints written by default hold the weights and the step count, but no optimizer, scheduler or RNG
state (`training_arguments.save_only_model: true`, to save disk space), so the optimizer starts fresh. To
be able to resume a run in full, start it with `training_arguments.save_only_model=false`; its checkpoints
then take about three times the space, but hardly more than the default ones if only the head is trained.

If a checkpoint holds a `scaler.pt`, the run that wrote it trained in fp16. Resume it with
`precision=fp16`, or remove that file to go on in another precision. Go by the file and not by the log:
until [#131](https://github.com/Inria-Chile/planktonzilla/pull/131) the `precision` key had no effect, and a
run on a GPU trained in fp16 by default even if its log says bf16 or fp32.

`model_push_to_hub=true` uploads the trained model to the Hub at the end of the run. The CLIP classifiers
(`model.type: clip`, for example `model=vit-base-clip-224-openai`) cannot be uploaded: they have no `config.json`,
without which `from_pretrained` cannot open a model. `pz_train` refuses such a run before it starts. Without the
upload they train like any other model, and their checkpoints stay in the run directory.

### Configuration system

Planktonzilla uses Hydra for hierarchical configuration management. You can override any configuration parameter:

```bash
# Use different model architecture
uv run pz_train model=efficientnet

# Apply different augmentation strategy
uv run pz_train augmentation=autoaugment

# Combine multiple overrides
uv run pz_train dataset=isiisnet model=resnet50 custom_loss=ldam training_arguments.learning_rate=1e-4
```

### Sweep hyperparameters

With `-m`, one command trains several times:

```bash
# Once for each value, one run after another
uv run pz_train -m experiment=base_lensless training_arguments.learning_rate=1e-4,1e-3

# The same, with the runs at the same time, each in a process of its own. They share the first GPU of this machine
uv run pz_train -m experiment=base_lensless training_arguments.learning_rate=1e-4,1e-3 hydra/launcher=local_submitit

# 15 runs, whose learning rate and weight decay Optuna chooses to raise val_f1
uv run pz_train -m experiment=base_lensless hparams_search=optuna
```

Each run has a directory in `logs/train/multiruns/<date>/`. Optuna also leaves the best values there, in
`optimization_results.yaml`; its search space and options are in
[`configs/hparams_search/optuna.yaml`](configs/hparams_search/optuna.yaml). It compares the runs by `optimized_metric`,
a metric of the validation split.

### Architecture

The training pipeline composes Hydra-configured datasets, models, and losses through the Hugging Face `Trainer`, then publishes the resulting checkpoint to the Hub — where external users load it with `AutoModelForImageClassification.from_pretrained`.

```mermaid
flowchart TB
  subgraph Configure["1 · Configure"]
    direction TB
    CLI["CLI<br/>pz_import_dataset · pz_train"]:::entry
    CFG["Hydra configs<br/>configs/"]:::cfg
  end

  subgraph Ingest["2 · Ingest"]
    direction TB
    DATA_IMPORT["planktonzilla/dataset_import/<br/>DatasetImporter subclasses"]:::code
    HF_DATA[("HF Hub<br/>project-oceania datasets")]:::ext
  end

  subgraph Train["3 · Train"]
    direction TB
    DATA["planktonzilla/dataset.py<br/>DatasetWrapper"]:::code
    MODEL["Model<br/>timm · HF · open_clip"]:::code
    LOSS["planktonzilla/loss.py<br/>AbstractHFLoss subclasses"]:::code
    TRAIN_LOOP["HF Trainer<br/>planktonzilla/train.py"]:::code
    TRACK["Tracking<br/>W&B · MLflow · trackio"]:::ext
    OUTPUTS["Local outputs<br/>logs/ · checkpoints/"]:::code
  end

  subgraph Publish["4 · Publish"]
    direction TB
    HF_MODEL[("HF Hub<br/>project-oceania models")]:::ext
  end

  SCRIPTS["scripts/*.sh<br/>SLURM launchers"]:::code
  TESTS["tests/<br/>smoke runs"]:::code
  CONSUMER(["AutoModelForImageClassification<br/>.from_pretrained"]):::consumer

  SCRIPTS --> CLI
  CLI --> CFG
  CFG -.->|configures| DATA_IMPORT
  CFG -.->|configures| TRAIN_LOOP
  CFG -.->|selects| MODEL
  CFG -.->|selects + params| LOSS
  DATA_IMPORT --> HF_DATA
  HF_DATA --> DATA
  DATA --> TRAIN_LOOP
  MODEL --> TRAIN_LOOP
  LOSS --> TRAIN_LOOP
  TRAIN_LOOP --> OUTPUTS
  TRAIN_LOOP -.->|metrics| TRACK
  TRAIN_LOOP --> HF_MODEL
  HF_MODEL --> CONSUMER
  TESTS -.->|smoke| TRAIN_LOOP

  classDef entry fill:#27348b,stroke:#1b2461,color:#fff
  classDef cfg fill:#e8eaf3,stroke:#27348b,color:#1b2461
  classDef code fill:#f4f5f7,stroke:#8a8f98,color:#2b2f36
  classDef ext fill:#fff3e0,stroke:#c9191e,color:#7a1013
  classDef consumer fill:#ffffff,stroke:#2b2f36,color:#2b2f36,stroke-dasharray:4 3
```

### Source datasets

Fifteen public plankton-imaging sources are assembled into `planktonzilla-17M`. Six more are in
the build registry but not yet in the published composite: **FREPJ-Z** (since v1.2, which it
enters with the v1.2 release; until then published on its own as
[`project-oceania/planktonzilla-frepj`](https://huggingface.co/datasets/project-oceania/planktonzilla-frepj)),
**DAPlankton**, and the four **Tara Pacific** deposits of [Mériguet et al.
(2025)](https://doi.org/10.5194/essd-17-2761-2025). Each has an importer config in
`configs/dataset_import/`:

| Source | `dataset` value | Images | Description | License |
| --- | --- | ---: | --- | --- |
| **Global UVP5** | `global_uvp5` | 7,414,467 | Underwater Vision Profiler 5, global deployment (largest contributor) | `cc-by-4.0` |
| **WHOI-Plankton** | `whoi` | 3,563,595 | Woods Hole Oceanographic Institution IFCB imagery | `mit` ⚠️ |
| **JEDI-Oceans** | `jedioceans` | 1,915,882 | JEDI oceanic plankton (CPICS) | `cc-by-sa-4.0` |
| **ZooScanNet** | `zooscan` | 1,451,745 | ZooScan scanned-sample plankton | `cc-by-nc-4.0` |
| **ZooCamNet** | `zoocamnet` | 1,286,590 | ZooCam in-situ imaging | `cc-by-4.0` |
| **UVP6Net** | `uvp6net` | 634,459 | Underwater Vision Profiler 6 | `cc-by-nc-4.0` |
| **ISIISNET** | `isiisnet` | 408,166 | In-Situ Ichthyoplankton Imaging System Network | `cc-by-nc-4.0` |
| **FlowCamNet** | `flowcamnet` | 301,247 | FlowCam imaging flow cytometry | `cc-by-nc-4.0` |
| **PlanktoScope** | `planktoscope` | 179,720 | PlanktoScope open-hardware microscopy | `cc-by-nc-4.0` |
| **MedPlanktonSet** | `medplanktonset` | 77,271 | Mediterranean plankton set | `cc-by-4.0` |
| **SYKE IFCB 2022** | `syke_ifcb_2022` | 63,074 | Finnish Environment Institute, Imaging FlowCytobot | `cc-by-4.0` |
| **PlanktonSet 1.0** | `planktonset1.0` | 60,736 | NOAA/Kaggle PlanktonSet | `other` ⚠️ |
| **SYKE ZooScan 2024** | `sykezooscan2024` | 22,753 | Finnish Environment Institute, ZooScan | `cc-by-4.0` |
| **ZooLake** | `zoolake` | 17,942 | Lake Greifensee (Switzerland) zooplankton | `cc-by-4.0` |
| **Lensless** | `lensless` | 6,400 | Lensless plankton microscopy (lab culture) | `cc-by-4.0` |
| **FREPJ-Z** (v1.2) | `frepj` | 88,686 | Freshwater zooplankton of Japanese lakes and reservoirs, 40×/100× microscopy — registry only, not in the published 17M yet | `cc-by-4.0` |
| **DAPlankton** | `daplankton` | 111,924 | Multi-instrument benchmark: 15 cultured classes imaged by IFCB, CytoSense and FlowCam, plus 31 Baltic field classes by IFCB and CytoSense — registry only, not in the published 17M yet | `cc-by-4.0` |
| **Tara Pacific Deck net** (v1.2) | `tara_pacific_decknet` | 1,581,623 | FlowCam surface micro-plankton, Atlantic + Pacific, 2016–2018 — registry only | `cc-by-4.0` |
| **Tara Pacific Bongo** (v1.2) | `tara_pacific_bongo` | 380,769 | FlowCam surface micro-plankton, reefs and lagoons — registry only | `cc-by-4.0` |
| **Tara Pacific HSN** (v1.2) | `tara_pacific_hsn` | 256,352 | ZooScan surface meso-plankton, high-speed net — registry only | `cc-by-4.0` |
| **Tara Pacific Manta** (v1.2) | `tara_pacific_manta` | 135,876 | ZooScan surface meso-plankton **and microplastics**, incl. the Great Pacific Garbage Patch — registry only | `cc-by-4.0` |

Note that the `dataset` column value does not always match the importer config stem (`whoi` vs
`whoi-plankton.yaml`, `zooscan` vs `zooscannet.yaml`, and three more). The mapping is recorded in
`constants.DATASET_IMPORT_CONFIGS`.

**DAPlankton**, like FREPJ-Z, does not copy its class dirs across unchanged. It is laid out as
`<subset>/<instrument>/<class>/`, over two subsets (15 cultured species; 31 Baltic Sea field
classes) and three instruments — FlowCam imaged the cultures only, so there is no `DAPlankton_sea/FC`
and the tree has five roots, not six. That is 46 class slots which are really 44 taxa, since
*Aphanizomenon flos-aquae* and *Pseudopedinella* sp. appear in both subsets. The importer merges the
five subset/instrument roots into one class dir per taxon — the same merge FREPJ-Z applies to its two
magnifications — and preserves the provenance as a filename prefix (`lab_cs_`, `sea_ifcb_`, …) that
stays readable in the `original_path` column. Its 31 sea classes are a strict subset of the 50 in
SYKE IFCB 2022, whose label scheme it follows.

#### The Tara Pacific sources have no archive

The four Tara Pacific deposits are the only sources in the registry that download no archive, and
it is worth knowing why before running one. Their SEANOE records
([102694](https://doi.org/10.17882/102694), [102697](https://doi.org/10.17882/102697),
[102336](https://doi.org/10.17882/102336), [102537](https://doi.org/10.17882/102537)) publish
**EcoTaxa TSV exports** — per-object metadata and morphological features, one `.tsv` per sample, no
vignettes — and point at seven public EcoTaxa projects for the images. EcoTaxa's own archive export
needs an account, so the files of these sources are built from the public read API instead: a
per-object manifest from `POST /api/object_set/{project}/query`, then one vignette per object from
`/vault`.

A build does not make those requests itself. It takes both from the backup
([Where the raw files come from](#where-the-raw-files-come-from)), where `pz_backup_sources` stored
them:

- **The manifests** (7 files, 329 MB) are pinned files like any archive. They are copied into
  `<data_dir>/tara_pacific_manifests/` before the vignettes are laid out, by `pz_planktonzilla` and
  by `pz_import_dataset` alike.
- **The vignettes** are read out of tar shards (10 files, 14.2 GB for the four sources) whose member
  names are the EcoTaxa vault paths. Each shard is downloaded once, verified, and read in one pass
  straight into `<class>/<objid>.jpg`. The shards are kept under the source's
  `…_raw_download/backup/` directory, so a rebuild reads them from disk.

Each import logs where its vignettes came from:
`«tara_pacific_manta»: X vignette(s) from the backup, Y from the EcoTaxa vault, Z already on disk, F failed, of N in «<imagefolder>».`

EcoTaxa is asked only for what the backup cannot serve, and under `raw_files_from=origin`, where the
importer walks the read API as described above:

- **A manifest that is not on disk and that the backup cannot serve** is paged from EcoTaxa.
- **A shard the backup cannot serve** costs one vault request for every vignette it holds, hundreds
  of thousands of them. The importer is therefore patient first: while the Hub does not answer, it
  waits 5 minutes and asks again, up to `max_download_retries` (default 5) tries per shard. Each
  wait is a warning that ends `Set raw_files_from=origin to skip the backup instead of waiting.` At
  the default that is 20 minutes of waiting for each shard while the Hub stays down, and the shards
  of a source are asked for one after the other: `tara_pacific_decknet`, with 5 shards, waits 100
  minutes before the vault takes over. Under `raw_files_from=backup_only` the first shard given up
  stops the run, after its 20 minutes. Nothing is waited on where waiting cannot help: a refusal (no
  access to the gated repo, or a token that cannot be sent), or the Hub client's offline mode
  (`HF_HUB_OFFLINE`), which it reads once, when the run starts. When a shard is given up, one
  warning says how many requests follow and why
  (`«tara_pacific_manta»: N vignette(s) are fetched from the EcoTaxa vault, one request each. The backup could not serve «vignettes-00000-of-00001.tar» (<reason>).`),
  and the vault serves those vignettes.
- **Under `raw_files_from=backup_only`** neither happens: a manifest or a shard that the backup
  cannot serve is an error that names the file, the reason and the two other values.

`max_download_retries` counts the tries of each file fetched from the backup and of each EcoTaxa
request (a page of a manifest, a vignette), as well as those patient tries of a shard. It does not
retry a publisher's archive downloaded through `datasets`. An import sets it with
`pz_import_dataset ... dataset_import.max_download_retries=<n>`, and a build with
`pz_planktonzilla 'import_overrides=["dataset_import.max_download_retries=<n>"]'`, quoted as shown.

**If your `data_dir` already holds a Tara Pacific imagefolder that was built from EcoTaxa** (by a
run that predates the backup, or one that had no access to it), its manifest was paged from EcoTaxa
by that run. When that manifest is not the file the backup pins, it stays in use all the same: the
vignettes on disk were placed by it, the imagefolder is counted against it, and the metadata step reads
its rows. The source is reused as it is, the backup is not asked for a manifest, and every build of
it logs one warning per manifest (a second look at the same manifest in that run, which
`pz_planktonzilla` makes, is one line at `INFO`):

```
«tara_pacific_manta»: the EcoTaxa manifest
«<data_dir>/tara_pacific_manifests/ecotaxa_project_1344.tsv» (1344) is not the file the backup
project-oceania/raw-plankton-datasets@a154434e4a73 pins (it is <n> bytes and the pin says <m>). It is kept,
because the imagefolder «<imagefolder>» was laid out from it: this source is imported as that
manifest lists it, not as the backup does. Nothing needs doing. An account with access to the backup
can rebuild the source from the pinned manifest and the backup's shards with `pz_planktonzilla
base=local 'sources=[tara_pacific_manta]' refresh=redownload`. Without that access the same command
fetches every vignette from the EcoTaxa vault again, one request each, and ends with a manifest
paged from EcoTaxa, which need not be the pinned file either. Setting raw_files_from=origin ends
this comparison.
```

Under `raw_files_from=backup_only` the sentence on an account without access says instead that the
command `stops with an error before it replaces this manifest or removes that imagefolder, because
raw_files_from=backup_only forbids EcoTaxa and its vault`.

Nothing is wrong with such a source, but it holds the objects EcoTaxa listed on the day of that
earlier run, not the ones every build from the backup holds. To move it to the pinned manifest and
the shards, rebuild it from an account with access to the backup:

```bash
uv run pz_planktonzilla base=local 'sources=[tara_pacific_manta]' refresh=redownload
```

This removes the imagefolder, installs the pinned manifests and fills the imagefolder again from the
shards. The imagefolder goes first, with a warning (`«tara_pacific_manta»: removing the imagefolder
«<imagefolder>». It was laid out from the EcoTaxa manifest «…» (1344), which a forced download is
replacing with …`), before the manifest it was laid out from is replaced: a run that stops in
between leaves no imagefolder to reuse, and the next run lays it out again. Deleting the imagefolder
by hand and re-running without `refresh=` does the same. Without access to the backup neither one
reaches the pinned state: the manifest is kept, or paged from EcoTaxa again under
`refresh=redownload`, and every vignette is fetched from the vault; under
`raw_files_from=backup_only` both stop with an error instead.

A manifest that is installed where there was none, under an imagefolder that holds vignettes (after
`<data_dir>/tara_pacific_manifests/` was deleted, or an imagefolder was copied without its
manifests), is taken to be the one they were laid out from. With a backup in use a warning says so
(`… The one just installed at «…» is taken to be it. …`), and says to delete the imagefolder and
re-run where that matters. Nothing is removed.

Practical consequences:

- **`dry_run=true` reports the manifests under `sidecars:`**, and `check_downloads` probes the
  manifests and the shards in the backup. The EcoTaxa project endpoints are probed for a manifest
  the backup cannot serve, and under `raw_files_from=origin`. A shard that the backup, answering,
  cannot serve (absent at the pinned commit, or not the pinned bytes) is a warning ending in
  `a real run fetches the vignettes it holds from the EcoTaxa vault instead, one request each`.
  When the backup as a whole is out of reach (no access to the gated repo, the Hub unreachable),
  no line names the shards: the `backup` line lists the source among those a real run takes from
  their publishers, and the source's own line counts its EcoTaxa project endpoints and its class map
  (`[ok  ] download:tara_pacific_bongo 3 target(s) reachable, …`). A real run then fetches every
  vignette it still lacks from the vault, one request each.
  There is no `.zip` to hand-download if both the backup and EcoTaxa are unreachable.
- The manifests in `<data_dir>/tara_pacific_manifests/` are **reused**: a manifest that is the pinned
  file is never fetched again, `refresh=redownload` included. Under `raw_files_from=origin` a
  manifest on disk is reused until deleted (or until `refresh=redownload`, which pages it again).
  The metadata step reads them too, with one EcoTaxa request per net sample and the Tara Pacific
  environmental table; it asks nothing per image.
- The vignette fetch is **resumable**: an image already on disk is skipped, so an interrupted run is
  finished by re-running it, not restarted. An import refuses to finish while more than
  `dataset_import.ecotaxa_max_missing_images` (default 0) vignettes are still missing.
- Because that imagefolder is filled one fetch at a time, "non-empty" does **not** mean "finished" —
  an interruption leaves it genuinely half-built. These importers therefore report completeness by
  COUNTING the images on disk against the objects their manifest names, so `pz_planktonzilla` resumes
  a partial imagefolder instead of carrying a fraction of the deposit into the composite as though it
  were the whole of it. The count is logged (`holds N of the M vignette(s) its manifest names`).
- Class folders are named from the committed `planktonzilla/dataset_import/tara_pacific_classes.tsv`
  map keyed by the EcoTaxa taxon id, **not** from the live display name — EcoTaxa renames taxa in
  place, and a renamed folder would silently repoint every `Raw_Labels` join key. A rename is
  reported; a taxon new to EcoTaxa is skipped rather than imported without a taxonomy row.

One upstream defect worth recording: the DeckNet deposit's `100% > 501 pixels` archive
(`.../00915/102697/data/114288.zip`) downloads in full and is still unreadable — its central
directory overshoots the file by exactly 4,000,000 bytes (checked 2026-08-26, two independent
downloads). Nothing here reads it; the images come from EcoTaxa either way.

#### Evaluated, not in the registry

The table above lists sources that **build**. One assessed deposit deliberately does not appear in
it: the peri-alpine ZooScan 2024 dataset of Lainé et al.
([10.57745/9ZD7JW](https://doi.org/10.57745/9ZD7JW), [issue
#13](https://github.com/Inria-Chile/planktonzilla/issues/13)), which publishes **11,079 annotated
ZooScan objects from Lakes Annecy, Bourget and Geneva as a table — and no images**. Its abstract
points at EcoTaxa for the vignettes but names no project, and EcoTaxa's anonymous API does not
disclose project ids, so there is nothing an importer could walk. What it holds, how that was
established, and the single identifier that would turn it into a KI-29-shaped EcoTaxa source are
recorded in [`docs/PERIALPINE_ZOOSCAN_2024.md`](docs/PERIALPINE_ZOOSCAN_2024.md) and
[KI-32](planktonzilla/planktonzilla_dataset/utils/KNOWN_ISSUES.md).

For training, `configs/dataset/` selects either the composite `planktonzilla` dataset or a single
source; **CIFAR-10** is also configured there as a generic sanity-check/smoke-test target.

### Licensing of the composite dataset

The authority on this is the dataset's own
[`LICENSE.md`](https://huggingface.co/datasets/project-oceania/planktonzilla-17M/blob/main/LICENSE.md)
on the Hub, not this repository — read it before redistributing anything. It licenses the corpus in
three layers: each image keeps its **source collection's** licence with no aggregate override; the
planktonzilla contributions (harmonised taxonomy, derived metadata, splits, docs, scripts) are
**CC BY 4.0**; and the compilation itself, including any sui generis database right, is **CC0 1.0**.

`planktonzilla-17M` aggregates sources under **five different sets of terms**, so no single license
can lawfully cover it — it holds both share-alike and non-commercial material, and those conditions
are mutually incompatible. Every image therefore carries its source's terms in two columns —
`license` (the slug, verbatim from that source's importer config) and `license_url` (where those
terms are stated).

The shares below describe the **published** dataset. The registry covers all 15 of its
sources plus the six joining them — `frepj` (v1.2), `daplankton` and the four `tara_pacific_*`
sources — so a from-scratch rebuild reproduces the same mix of terms: all six add `cc-by-4.0`
images only.

| License | Images | Share | Reuse |
| --- | ---: | ---: | --- |
| `cc-by-4.0` | 8,870,555 | 50.97% | attribution |
| `mit` ⚠️ | 3,563,595 | 20.48% | attribution — but see KI-14 |
| `cc-by-nc-4.0` | 2,975,337 | 17.10% | attribution, **non-commercial only** |
| `cc-by-sa-4.0` | 1,915,882 | 11.01% | attribution, **share-alike** |
| `other` ⚠️ | 60,736 | 0.35% | unstated — see KI-15 |
| `cc0-1.0` | 17,942 | 0.10% | public domain — **no attribution required** |

The practical consequence: **17.1% of the corpus may not be used commercially** and a further
11.0% imposes share-alike on derivatives. Filter before you train:

```python
from datasets import load_dataset

ds = load_dataset("project-oceania/planktonzilla-17M", split="train")
commercial = ds.filter(lambda row: row["license"] in {"cc-by-4.0", "mit", "cc0-1.0"})  # 12,452,092 images
```

Two entries deserve a second look before you rely on them — `whoi` (`mit` is the license of a
*code* repository, and it covers a fifth of the corpus) and `planktonset1.0` (`other` states
nothing at all). Both are recorded exactly as their importer config states them, and both are
written up as **KI-14 / KI-15** in
[`KNOWN_ISSUES.md`](planktonzilla/planktonzilla_dataset/utils/KNOWN_ISSUES.md).

The slugs live in `constants.DATASET_LICENSES`, transcribed from `configs/dataset_import/*.yaml`,
which stay the upstream source of truth: `tests/test_dataset_licenses.py` fails if the two ever
drift apart, or if a source in the published dataset has no recorded terms.

### Loss functions for imbalanced learning

Planktonzilla includes specialized loss functions designed for imbalanced plankton classification:

- **FocalLoss**: Addresses class imbalance through dynamic loss weighting
- **LDAMLoss**: Label-Distribution-Aware Margin loss
- **AsymmetricLoss**: For multi-label classification scenarios
- **RobustAsymmetricLoss**: Enhanced version of asymmetric loss
- **MaximumMarginLoss**: Margin-based learning approach
- **BalancedMetaSoftmaxLoss**: Meta-learning approach for class balance

### Experiment tracking

Integrate with popular experiment tracking tools:

```bash
# Enable Weights & Biases tracking
uv run pz_train tracking.use_wandb=true

# Enable MLflow tracking
uv run pz_train tracking.use_mlflow=true

# Enable Trackio
uv run pz_train tracking.use_trackio=true
```

### Development

#### Running Tests

```bash
# Run all tests
uv run pytest

# What CI runs — skips the slow HF Trainer / Hub integration matrices
uv run pytest tests/ --ignore=tests/test_train.py --ignore=tests/test_datasets.py

# Run with coverage
uv run pytest --cov=planktonzilla

# Run specific test file
uv run pytest tests/test_datasets.py
```

The tests CI runs mock the network: none reaches NCBI, Wikidata, WHOI, EcoTaxa or the Hugging Face
Hub. `tests/conftest.py` fails a test that asks the Hub through the backup reader (`source_backup`),
and, outside `tests/test_train.py` and `tests/test_datasets.py`, one that sends a request through
`requests` or builds `pz_backup_sources` a client of the real Hub. Each test CI runs sees a
placeholder in place of `HF_TOKEN` (where it is set) and no saved Hub login. The two modules CI
skips, `tests/test_train.py` and `tests/test_datasets.py`, read the gated `project-oceania/lensless`
dataset from the real Hub, with your own credentials (`HF_TOKEN` or the login `hf auth login`
saved).

#### Code Quality

```bash
# Lint and format — the paths CI checks
uv run ruff check planktonzilla/ tests/
uv run ruff format planktonzilla/ tests/
```

Pass the paths explicitly: `notebooks/` is inside ruff's `include` (so notebooks *can* be linted
on demand) but CI checks only `planktonzilla/` and `tests/`, and the notebooks are not currently
clean.

#### Dependency isolation

`tests/test_dependency_isolation.py` asserts that heavy visualization packages (`gradio`,
`plotly`, `kaleido`) appear in **no** dependency group and at **no** module scope under
`planktonzilla/`. `pz_sankey` renders its own SVG and embeds its own assets, so the training and
dataset core stays free of a viz stack. Function-local imports remain compliant if an opt-in
surface is ever reintroduced.

#### Adding New Datasets

1. Create a dataset configuration in `configs/dataset/your_dataset.yaml`
2. Ensure your dataset is available on Hugging Face Hub
3. Test with: `uv run pz_train dataset=your_dataset`

A new **source** of the composite dataset (an importer config in `configs/dataset_import/` and an
entry in the `datasets` registry) is imported from its publisher until it is in the backup. Its
config inherits `backup_source: null`, which means "no backup copy". To make it build from the
backup ([Where the raw files come from](#where-the-raw-files-come-from)), in this order:

1. Back it up and refresh the pins in one run, then commit the rewritten
   `planktonzilla/dataset_import/raw_backup_pins.json`:
   `pz_backup_sources 'sources=[your_source]' update_pins=true`. Before it writes them, the run's
   `WARNING` of what the new pins change should name only the new source, as `new in the pins,
   with <N> file(s)`.
2. Set `backup_source: your_source` in its `configs/dataset_import/<stem>.yaml`. The value is the
   source's registry `name`, which is its folder in the backup repo.
3. Check the route:
   `uv run pz_planktonzilla base=local 'sources=[your_source]' dry_run=true check_downloads=all`
   reports its files as `checked in the Hub backup`.

The order matters. A `backup_source` that the committed pins do not hold stops the import when the
importer is created (`The backup pins hold no source named «your_source»`). Until step 2 the source
keeps working from its publisher, and `raw_files_from=backup_only` is refused for it.
`tests/test_backup_route.py` holds every source of the registry to this: its config names its
backup, and every file it downloads is pinned.

#### Custom Loss Functions

1. Implement your loss class inheriting from `AbstractHFLoss` in `planktonzilla/loss.py`
2. Add configuration file in `configs/custom_loss/your_loss.yaml`  
3. Loss functions must handle `ImageClassifierOutputWithNoAttention` input format
4. Test with: `uv run pz_train custom_loss=your_loss`

<div align="center">
  <strong>Built with ❤️ by <a href="https://inria.cl/">Inria</a>.</strong>
</div>
