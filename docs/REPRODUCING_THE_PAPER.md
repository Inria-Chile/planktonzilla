# Reproducing the paper

How to regenerate every table, figure and number of

> A. G. Contreras Montanares, L. Valenzuela, L. Martí and N. Sanchez-Pi, *Planktonzilla: Multimodal dataset
> and models for understanding plankton ecosystems*, [arXiv:2606.00080](https://arxiv.org/abs/2606.00080)
> (v1, 22 May 2026)

with the code of this repository, what each step costs, and where the published artefacts give other numbers
than the ones the paper prints. Two kinds of number are not computed here: those the paper takes from another
work (section 1.1: zero-shot accuracies of 1.0% to 6.1% on a benchmark of 4,080 images of WHOI-Plankton, from
the BioCLIP 2 paper) and the processing and training times of its Appendix B.

- [At a glance](#at-a-glance)
- [Setup](#setup)
- [The dataset: section 2](#the-dataset-section-2)
- [The experimental data: section 3.1](#the-experimental-data-section-31)
- [Training: Tables 5 and 6](#training-tables-5-and-6)
- [Evaluation: Tables 2, 3 and 7](#evaluation-tables-2-3-and-7)
- [Figure 4](#figure-4)
- [From the arrays the authors stored](#from-the-arrays-the-authors-stored)
- [Where the paper and the published artefacts differ](#where-the-paper-and-the-published-artefacts-differ)
- [What has been run](#what-has-been-run)

## At a glance

One command per element. `pz_paper` is the entry point added for this purpose (`pz_paper --help`); the
training commands are the repository's own, with one preset per run of the paper.

| Element of the paper | Command | Needs |
| --- | --- | --- |
| The counts of sections 2.1 and 2.2, Tables 1 and 8 | `pz_paper stats` | nothing: the label counts of the pinned revision ship with the package |
| Table 4, and the availability of the geo-environmental variables | `pz_paper stats` | the metadata copy |
| Eq. 1–5, Figure 2 | `pz_paper diversity` | nothing |
| Figure 3 (taxonomy tree) | `pz_paper figure3` | nothing |
| Figure 1 (sampling map) | `pz_paper figure1` | the metadata copy (0.25 GB read once, 136 MB kept), Natural Earth coastlines |
| Section 2.1: the lineages re-derived from WoRMS | `pz_worms_lineage` | nothing: the service answers of 27 December 2026 ship with the package |
| The composite itself, fifteen sources | `pz_planktonzilla --config-name planktonzilla_paper` | the source archives; three weeks on 48 cores, says the paper |
| Section 3.1: the splits of Experiments 1 and 2 and of Appendix C | `pz_paper splits` | the metadata copy |
| The images of the splits | `pz_paper materialize` | 37 GB of the 91 GB of the published dataset, 30 GB of disk |
| Shards for contrastive training | `pz_paper export-clip` | the materialised splits |
| Table 5: the four CLIP fine-tunings | `sbatch scripts/train_clip_paper.sh clip_pretrain=paper_vit_…` | 64 GPUs; 10 to 15 hours a run, says the paper |
| Model selection, and the layout of the released models | `pz_select_clip_checkpoint`, `pz_export_clip` | a finished run |
| Table 6: the two supervised classifiers | `pz_train experiment=paper_supervised_vit_…` | the materialised splits, a GPU (the presets are written for one; a launch on another allocation is refused, with the batch that fits it when one does); 2 to 3.5 hours a run, says the paper |
| Tables 2, 3 and 7 | `pz_paper evaluate --model …`, then `pz_paper tables` | a GPU, the materialised splits |
| Figure 4 | `pz_paper figure4` | the supervised ViT-B/16 classifier's features |

## Setup

```bash
git clone https://github.com/Inria-Chile/planktonzilla.git
cd planktonzilla
uv sync
```

`uv sync` installs the `dev` group as well; the figures need it (matplotlib, cartopy, seaborn, openTSNE).
Nothing of it is imported by the training or the dataset build.

**One directory.** Every `pz_paper` command reads from and writes under one root, `data/paper` in the
repository unless `--root DIR` or `PZ_PAPER_ROOT` says otherwise, so none has to be told where the one before
it wrote (a copy of the package installed outside a checkout uses `data/paper` under the working directory):

```text
data/paper/
├── metadata/project-oceania__planktonzilla-17M@7fd542ef9fc9/   pz_paper metadata
├── statistics/                                                  pz_paper stats
├── diversity/                                                   pz_paper diversity
├── figures/                                                     figure1 … figure4
├── splits/                                                      pz_paper splits
├── experiment/                                                  pz_paper materialize   (or $PZ_PAPER_DATA)
├── clip/                                                        pz_paper export-clip
├── evaluation/<model>/                                          pz_paper embed, score
├── evaluation/tables/                                           pz_paper tables
╰── evaluation_cached/                                           pz_paper cached, score-arrays
```

**One revision.** Everything is computed from
[`project-oceania/planktonzilla-17M`](https://huggingface.co/datasets/project-oceania/planktonzilla-17m) at
commit `7fd542ef9fc99e6e850bed06bbd8884f43192347` (17,404,047 rows in 189 shards), pinned in
`planktonzilla/paper/constants.py`. A branch name would let the numbers move under a rerun. It is not the
state the paper was computed from: that one is no longer on the Hub, which is where most of the
[differences](#where-the-paper-and-the-published-artefacts-differ) come from.

**Access.** The dataset and the two baselines (`imageomics/bioclip`, `imageomics/bioclip-2`) are public, and
every command that reads them works without a token. The Hub counts what an address downloads without one
and slows or refuses it past a quota, and it limits the requests an address makes (it answers 429). A shard
whose read is refused is read again after a wait; a command that ends on a refusal is run again later and
continues. Log in before copying the images. The
four released Planktonzilla CLIP models are gated: ask for access on their Hub pages, then
`hf auth login` (or set `HF_TOKEN`). One more gated model is read, for its list of class names only, by the
commands that work [from the arrays the authors stored](#from-the-arrays-the-authors-stored). The two
supervised classifiers are not published; they are [trained](#the-supervised-classifiers-table-6) here.

## The dataset: section 2

### A copy of the metadata

```bash
pz_paper metadata
```

reads every column of the published dataset except the images, by Parquet column projection: 0.25 GB of the 91
GB go over the network, in 1,134 range requests, and 136 MB are kept. It takes between one and three minutes,
longer when the Hub answers 429 and the command waits. Everything section 2 says about the dataset, and the
assignment of every image to a split, is a function of these columns. A row is identified by its position in
the published dataset (`row_idx`), which is what lets a split computed here be applied to the images later.

`pz_paper metadata --source <directory>` copies a local download of the dataset instead. A download that
lacks shards is refused, with their names: the files are named `train-NNNNN-of-00189.parquet`, and the rows
of a part of them would be numbered otherwise, which gives other splits.

### Counts and Tables 1, 4 and 8

```bash
pz_paper stats
```

writes `statistics/dataset_statistics.md`, in which every number of the paper stands beside the one measured,
and one CSV per table:

| File | Holds |
| --- | --- |
| `headline.csv` | the counts of section 2.1: images, sources, imaging systems, plankton images and classes, the shares labelled to species and to genus |
| `table1_sources.csv` | Table 1 (constituent datasets) and Table 8 (licences and origins), one row per source |
| `root_classes.csv` | what the images are: living, detritus, artefact, inert |
| `taxa_per_rank.csv` | the number of taxa per rank of section 2.2 |
| `proposed_label_rule.csv` | how the proposed label of each label follows from its lineage, and whether a label without one kept its original annotation |
| `differences.csv` | every comparison in which the paper and the published dataset disagree |
| `table4_schema.csv` | Table 4 (features) beside the columns of the published dataset |
| `metadata_coverage.csv` | the availability of the geo-environmental variables per source |

The last two need per-image columns and are written when a metadata copy exists. Without one the command uses
the table of label counts that ships with the package
(`planktonzilla/paper/data/class_counts_7fd542ef.parquet`, one row per source label), downloads nothing and
takes half a second.

### Equations 1 to 5 and Figure 2

```bash
pz_paper diversity
```

writes the four 15 × 7 tables (Shannon diversity, Shannon evenness, novelty score, taxonomic coverage; one
row per source, one column per rank) and `figures/figure2.png`. The definitions are the ones that reproduce
the published figure: natural logarithm; the population is the plankton images that have a Kingdom; the class
of an image at a rank is the value of that rank's column; images that lack the rank are left out and the
shares renormalised; evenness is 0 for a source with a single class at the rank.

Figure 2 of the paper is a lossless raster, so its cells can be read back. `diversity/figure2_agreement.csv`
compares every cell of the regenerated tables with the colour bin of the published figure. A bin is one of
the 256 entries of viridis, 1/256 of the colour bar; six cells of the figure have a colour that two
neighbouring entries share in a raster, and their bin is the two entries:

| Panel | Cells | Same colour bin | Within one bin |
| --- | --- | --- | --- |
| Shannon diversity | 105 | 93 | 98 |
| Shannon evenness | 105 | 91 | 96 |
| Novelty score | 105 | 73 | 94 |
| Taxonomic coverage | 105 | 95 | 98 |

The cells that differ are concentrated in PlanktoScope, Zoolake and PlanktonSet 1.0: the figure was drawn
from a taxonomy snapshot slightly older than the published revision. At the rank of species, what the snapshot
had can be read in the paper's Figure 3: "karenia spp" and "pseudo-nitzschia chain", for labels the published
table gives no species, and both "ceratium gravidum" and "tripos gravidum", for two labels it calls *Tripos
gravidus*. With these names the dataset has the paper's 201 species, and the cells of the Species column that
have the paper's colour go from 45 to 56 of 60, all 60 within one bin. The other columns keep their differences.

### Figure 1

```bash
pz_paper figure1
```

draws the sampling locations of the six sources that have coordinates (12,989,886 images, 74.6%) with the
frame, colours, legend and marker size of the published figure: one marker per position rounded to two
decimals, 2,994 of them (3,610 as stored; the picture is the same). The default file is a PNG of 3985 × 1721
pixels; `--out figure1.pdf` writes the map as vectors with the markers as one raster layer of 3973 × 1710
pixels, which is the size of the layer in the paper's PDF. `figure1_locations.csv` beside it gives the number
of positions and of images per source.

The coastlines are cartopy's Natural Earth files, downloaded on first use into cartopy's data directory.
`--natural-earth-dir DIR` (or the variable `CARTOPY_DATA_DIR`) names a directory that already holds them.
When they cannot be had, or the copy that is there cannot be read, the command warns and draws the same
points on a plain grid; `--no-basemap` asks for that map. `--offline` refuses to fetch a missing metadata
copy.

### Figure 3

```bash
pz_paper figure3
```

draws the taxonomy tree of the plankton classes, one column per rank, at the size of the published figure
(1040 × 1583 pixels). A bar counts the source labels mapped to its taxon, which is the weight that fits the
published figure: its kingdom bars are 45.2 / 49.9 / 0.7 / 3.2 / 1.0 % of the height (Animalia, Chromista,
Protozoa, Bacteria, Plantae), where labels give 44.2 / 50.5 / 0.8 / 3.3 / 1.1 %, distinct lineages 35.3 / 58.8 /
1.3 / 2.7 / 1.8 % and images 56.7 / 35.0 / 0.2 / 7.9 / 0.2 %. `--weight classes` and `--weight samples` draw
the two other readings.

The published dataset has 1,228 plankton labels with a lineage. The paper's taxonomy table has 1,231: three
labels of PlanktoScope (*Dinobryon*, *Podon*, *Ptychocylis*) have no image in the published dataset.
`pz_paper figure3 --table` draws the table instead of the dataset, and `--table FILE` another table.

The taxa stand in the paper's order, and the phyla have its colours, which go round by position. It is the
order in which the rows of the table name them when they are sorted by `qualifier`, then by proposed label: the
eggs come first, and with them Arthropoda, Chordata, Mollusca and Myzozoa. The 29 phyla, and every class and
order whose name can be read in the published figure, come in the same sequence here. What differs:

- the gaps between the bars, which here leave room for the names;
- the size of the names in a crowded column, where they run into each other in the published figure and are
  small here (`--out figure3.pdf` keeps them readable);
- the data, since the published figure was drawn from an earlier state of the table: it has 200 species where
  the dataset has 198 (three the dataset has not, and not *Katablepharis remigera*), and other names the
  dataset does not have, such as a class "Bacillariophyceae" beside "bacillariophyceae";
- the place of two taxa, for the same reason. Oithonidae, with its genus *Oithona*, is the first of the
  Cyclopoida in the published figure and the fourth here: it comes first if the label
  `copepod_cyclopoid_oithona_eggs` of PlanktonSet 1.0 has the qualifier `egg`, as its `copepod_calanoid_eggs`
  has. The genus *Mediopyxis* is the last of the diatoms there and the fourth of the Lithodesmiaceae here: it
  comes last if its one label, of PlanktoScope, has the class, the order and the family with a capital, and the
  figure shows the three beside those without one.

### Building the composite from its sources

```bash
uv run pz_planktonzilla --config-name planktonzilla_paper dry_run=true    # the plan and the local checks
uv run pz_planktonzilla --config-name planktonzilla_paper output_dir=data/planktonzilla-paper
```

`configs/planktonzilla_paper.yaml` is the default build (`configs/planktonzilla.yaml`) with two keys set:
`sources`, the fifteen sources of the published dataset instead of the whole registry (21 today), and
`taxonomy_csv_path`, the taxonomy table the published dataset was built with. Every other key keeps its default
and can still be given on the command line. Nothing is pushed unless `push_to_hub=true`. The raw files come
from the gated backup when the account can read it and from the publishers otherwise; `raw_files_from=origin`
asks the publishers only. A selection of the registry is a partial build, so the command refuses to write over
an existing `output_dir`: give a new one, or `allow_partial_overwrite=true`. Run it from the repository root:
the command looks for the checkout from the current directory and does not start outside it, and Hydra writes
`make_planktonzilla.log` where it is started.

The dry run downloads nothing. Among its lines:

```text
Rebuilding    : 15/21 sources (isiisnet, whoi, flowcamnet, lensless, medplanktonset, uvp6net, zoocamnet, zooscan, planktonset1.0, syke_ifcb_2022, planktoscope, global_uvp5, zoolake, jedioceans, sykezooscan2024)
Taxonomy table: <repository>/planktonzilla/paper/data/planktonzilla_taxonomy_paper.csv (sha256 e79b72ada025407c70d32732db4918db8fa0bcd0f3adc68021651267a90a2d2b)
PRE-FLIGHT: 4 ok, 0 warning(s), 0 blocking failure(s)
DRY RUN complete; nothing was modified.
```

With `check_downloads=all raw_files_from=origin` the dry run also asks every publisher whether it still serves
its archives, without downloading them.

**The taxonomy table of the paper.** `planktonzilla/paper/data/planktonzilla_taxonomy_paper.csv` holds the
1,485 rows of the fifteen sources as they were before the curation of 2026-12-12: the first 1,486 lines of the
table at commit `963024a`, sha256 `e79b72ad…2d2b`. Applied to the published dataset by (`dataset`,
`original_label`), it gives each of the 1,482 published classes (17,404,047 images) the seven ranks,
`proposed_label`, `plankton`, `root_class` and `qualifier` it has there, and its five taxon identifiers: no
difference in any of the sixteen columns. It marks 3,749,405 images as plankton (the paper: 3.74M). Three of
its rows have no published image (PlanktoScope *Dinobryon*, *Podon* and *Ptychocylis*).

`planktonzilla_taxonomy.csv`, which a default build applies, has been curated since and is ahead of the paper
on purpose. On 2026-12-27 it gave 364 of the 1,482 classes (1,051,733 images) another taxonomy, marked
3,809,880 images as plankton, and gave 1,221 classes (3,778,100 images) other identifiers.

The two tables have the same columns, so a build says which one it applied. The plan prints the path and the
sha256, and the saved dataset keeps the file's name and the sha256 in its description (`dataset_info.json`):
`Taxonomy table: planktonzilla_taxonomy_paper.csv (sha256 e79b72ad…), applied to every row.` A run that carries
rows over from a base names the rows the table was applied to. The line stays with the dataset on disk:
`push_to_hub` does not carry a description to the Hub.

**What a rebuild does not reproduce.** The reference artefact of the paper is the published revision
`7fd542ef`. A rebuild gives a dataset of the same sources and labels, not the same file:

- **Row order.** Published: GlobalUVP5Net, PlanktoScope, SykeIFCB2022 and PlanktonSet 1.0 first, then the other
  eleven sources alphabetically. A build: the order of the registry.
- **Columns.** Published: 28. A build: 31 (`license`, `license_url`, `custom_metadata` and `validation_issues` were
  added since, and `Humidity` moved to `custom_metadata.instrument_humidity`), in another order. The published
  `Temperature` is `water_temperature` in a build and holds water temperature only (KI-42). A build keeps every
  recorded value and says what is wrong with it in `validation_issues`.
- **`original_path`.** The published values keep the split directory for Lensless and Zoolake and are a bare
  file name for GlobalUVP5Net; a build writes `/<class>/<file>` for every source. 7,438,809 rows (42.7%).
- **`timestamp`.** Published: 3,561,936 WHOI rows and 4 PlanktoScope rows, as dates. A build also fills it from
  what each source records and from file names, with the time of day where there is one.
- **Geo-environmental metadata.** Each importer extracts it from its source's own records, so a build has values
  that the published dataset lacks or holds differently; see below.
- **JEDI labels.** The published paths name 111 class folders for 95 labels: 16 folders differ from a label by
  letter case only (1,609 rows). The importer makes one class per folder, so on a case-sensitive file system a
  build would give 111 labels, 16 of them without a row in the table. This is inferred from the published paths
  and the code; the 23 GB archive was not downloaded.
- **Zoolake and JEDI.** No completed import with the present importers is on record (KI-24).

The build itself was not run for this guide: about 100 GB of archives, and the metadata of each source. What
was run is the plan, the pre-flight, and builds of small synthetic sources through the same code, in the tests.

**Geo-environmental metadata.** Each importer extracts the records of its own source
(`planktonzilla/dataset_import/metadata.py` and `metadata_sources/`): from its archive, from tables published
beside it, from EcoTaxa (old object ids are mapped by `migrated_ids` and the projects are read in pages, not one
request per image), from the WHOI IFCB dashboard (one export, then one `.hdr` per bin) and from the file names.
A value that a source does not record is left empty, and one that is constant for a station, joined in time from
a sensor or taken from a paper says so in `custom_metadata`. `syke_ifcb_2022`, `sykezooscan2024` and `lensless`
record nothing per image. The depths of GlobalUVP5Net in the deposit read today are 1.2 m deeper than the
published ones (KI-40).

A request that still fails after its retries stops the build, as does an extraction that yields nothing. The
table of each source is kept in `<data_dir>/metadata/`, and the requests are counted:

- each source ends with a line such as
  `Metadata requests for «flowcamnet»: 3 requests: 1 ok, 2 not found, 0 other status, 0 transport error.`,
  logged as a warning when any request was not answered with a 200;
- a service that answers none of the first 100 requests of a source with a 200 is named at once, so that the
  build can be stopped at the start of the source and not after days;
- the build ends with the same lines for every source that asked a service, and saves the counts beside the
  dataset in `<output_dir>.metadata_fetch_report.json`:
  `{"sources": {"flowcamnet": {"requests": …, "ok": …, "not_found": …, "other_status": …, "transport_error": …}}}`.

One count is one request. `ok` means that the service answered, not that its answer held a position.

The file reports on the dataset beside it, not on the last run. The build of the paper has no base, so its file
holds the counts of the sources that asked a service during it and nothing else. A later run that keeps some of
those rows, one source refreshed in place (`base=local sources=[whoi]`) or the taxonomy re-synced
(`base=local sources=[]`), keeps their counts: a source carried over from a base has what the report beside
that base says of it, a rebuilt source the counts of the run that rebuilt it, and a dropped source leaves the
file. When the base brings no report (`base=hub`, or a directory with no readable report beside it), what the
services answered for the rows carried over is not known, and their sources are listed under a second key,
`"carried_over_without_counts": ["isiisnet", "whoi", …]`, whether or not they ask a service, until a run
rebuilds or drops them. A file with nothing left to say is removed. A report that cannot be read or written
costs a warning, not the run.

The published values of FlowCAMNet, UVP6Net, ZooScanNet and GlobalUVP5Net were asked of EcoTaxa one image at a
time, under the object id in the file name. In December 2026 EcoTaxa answered 404 for 56 of 56 such ids sampled
from the published dataset, because it has renumbered its objects since; the importers look them up through
`migrated_ids` instead. WHOI still answers: on 40 bins the live values were the published ones for position,
depth, temperature and humidity (40 of 40), and for the date on 35.

**Counting the published dataset again.**

```bash
uv run pz_sankey --dataset-repo project-oceania/planktonzilla-17M \
    --revision 7fd542ef9fc99e6e850bed06bbd8884f43192347 \
    --csv planktonzilla/paper/data/planktonzilla_taxonomy_paper.csv \
    --save-samples samples_7fd542ef.json --out flow_7fd542ef.html --no-assets
```

counts the images per source, proposed label and root class straight from the Hub. It reads the footer of each
of the 189 shards and three columns of labels, and no image: 6,242,666 of the 91,174,191,772 bytes, in 47
seconds without a token. The last line of the scan gives the bytes read. Result: 17,404,047 images (the paper:
17.4M), 15 sources, 1,135 classes. The saved file is byte for byte the `samples.json` of the repository, and
its totals per source are those of the class table `pz_paper stats` reads. The Hub client logs one line per
request on the way, about 6,400 of them, and `--no-assets` keeps the page from fetching its fonts and logo.

### The lineages of section 2.1, re-derived from WoRMS

Section 2.1 says that the taxonomic lineage of every class label was retrieved from WoRMS, that "for EcoTaxa
datasets, the last valid taxonomic rank was extracted from the provided lineage" (footnote 2), and that "when
a valid lineage was found, the proposed label corresponded to the deepest valid taxonomic rank". The
repository held the outcome of that step, the taxonomy table, and no code for it. `pz_worms_lineage` is that
step, run next to the table: it derives each lineage again and reports how far the table agrees. It never
writes the table.

```bash
pz_worms_lineage                                # the report for the paper's table: offline, 0.2 s
pz_worms_lineage --rows-csv lineage_rows.csv    # the same, and one line per row of the table
```

The report is computed from a snapshot of the service answers that ships with the package
(`planktonzilla/planktonzilla_dataset/utils/worms_lineage_paper_snapshot.json`, 188 kB): for each AphiaID its
name, rank, status, accepted id and seven ranks; for each label the AphiaIDs of its exact matches; for each
EcoTaxa id its name and seven ranks. The command opens no connection and prints the same text on every run.
`lineage_rows.csv` gives, for each of the 1,485 rows, the table's lineage, the lineage by AphiaID, by name and
by EcoTaxa id, the ranks on which each differs from the table, and the label of the deepest rank of each.

To ask the services again, or to compare another table:

```bash
pz_worms_lineage --table planktonzilla/planktonzilla_dataset/planktonzilla_taxonomy.csv \
    --snapshot worms_lineage_head.json --refresh-snapshot
```

This is the only stage that uses the network. For the paper's table it sent 799 requests to the REST services
of WoRMS and EcoTaxa in 24 minutes: one at a time, a pause after each answer at least as long as the answer
took, a timeout of two minutes, five attempts. The requests carry taxon names and identifiers of the table and
nothing else, and a harvest that fails leaves the snapshot as it was.

A WoRMS classification holds every rank between the root and the taxon. It is reduced to the seven ranks of the
table with the conventions of the paper's table: lower case, no subgenus, the `Species` column holding the
epithet only, the ranks in between (subphylum, superfamily, ...) and below the species dropped, and a
placeholder (`Chaetocerotanae incertae sedis`) written as the taxon it stands under, which is what the paper's
table has on 34 of the 35 rows concerned. Without that last convention 51 rows would differ by AphiaID
instead of 19. The table at HEAD leaves such a rank empty.

Measured on the paper's table (`planktonzilla/paper/data/planktonzilla_taxonomy_paper.csv`, 1,485 rows) with
the answers of 27 December 2026:

| The paper | Measured |
| --- | --- |
| "the proposed label corresponded to the deepest valid taxonomic rank" | holds for all 1,293 rows that have a lineage, on the table's own lineage |
| the lineage retrieved from WoRMS, taken by the AphiaID the row cites | WoRMS still knows all 596 distinct AphiaIDs; 1,274 of the 1,293 rows (98.5%) agree on every rank, 19 differ; on 13 rows the proposed label is not the deepest rank of the cited record |
| the same, taken from the annotation (name matcher, the label as written, exact matches only) | of the 1,293 rows with a lineage, 793 name one record, 26 are homonyms the name does not decide, 474 are not names WoRMS knows; of the 793, 703 (88.7%) agree on every rank, 743 (93.7%) counting the taxon WoRMS redirects to |
| footnote 2, the lineage EcoTaxa provides | cannot be derived from the table: EcoTaxa knows 16 of the 263 distinct `ecotaxa_ID` values and none of them names the taxon of its row |

Rows differing per rank, Kingdom to Species: 1 / 2 / 6 / 7 / 7 / 6 / 8 by AphiaID, 7 / 12 / 17 / 19 / 26 / 64
/ 38 by name.

The 19 rows that differ by AphiaID are of four kinds:

- 10 rows whose lineage goes deeper than, or beside, the record they cite.
  `medplanktonset / Tenuicylindrus_belgicus` cites the family Leptocylindraceae,
  `lensless / BLEPHARISMA AMERICANUM` the genus, and `zoocamnet / Cladocera` is filed under the fossil bivalve
  genus *Cladoceramus* with the AphiaID of Bivalvia.
- 3 rows with the subphylum Hexapoda in the Class column (`zooscan / Insecta`, `global_uvp5 / Chaeteessa`,
  `whoi / Ephemera`).
- 1 row with the AphiaID of another taxon: `global_uvp5 / Echidnophaga` cites 112045, a foraminiferan genus
  named Siphonaptera.
- 5 rows where WoRMS has no rank today, or another one, where the table has one (`Katablepharis_remigera`,
  `Mediopyxis`, `Microstella`, `Eucampia cornuta`, `Pseliodinium_fusus`).

The 13 rows whose label is not the deepest rank of the cited record are the first ten, `Echidnophaga`, and the
two Hexapoda rows that cite the subphylum. `KNOWN_ISSUES.md` already records the Cladocera and Echidnophaga
rows; the table at HEAD has corrected the first and still cites 112045 for the second.

What the comparison by name adds:

- 474 of the 1,293 annotations that have a lineage are not names WoRMS can match exactly, among them every
  lineage row of JEDI-Oceans (65, `LClass_26.Chaetognatha`), 109 of the 110 of PlanktonSet 1.0
  (`acantharia_protist`; the other, `ephyra`, has two exact matches and is one of the 26 homonyms), and the
  EcoTaxa display forms (`part<Crustacea`, `eudoxie_Abylopsis tetragona`). Their lineages cannot come from a
  lookup of the annotation alone; the tool does not guess how such labels were reduced to a name.
- An identifier and a lineage that were copied together agree with each other whatever they are worth. The
  nine `Ctenophora` rows cite the diatom genus *Ctenophora* (AphiaID 163921) and carry its lineage, so they
  agree by AphiaID; by name, `Ctenophora` has four exact matches, the phylum and three diatom genus records.
  `planktoscope / Favella` sits under an ostracod genus (581996) where the name also gives the tintinnid
  (172431). The table at HEAD has moved both to what the name gives.
- A name sent as written is not always the taxon meant. `Pseudonitzschia` is a monogenean flatworm genus,
  `Ciliata` a fish genus, `cypris` an ostracod genus, `actinula` a misspelt bivalve genus; the table is right
  and the lookup wrong on these rows. Near and phonetic matches are not used at all.
- Where WoRMS does not treat the cited record as the accepted one (28 rows, 21 AphiaIDs), the table follows the
  record it cites on 27 rows. 18 of the 28 are diatom names WoRMS marks "unassessed" and redirects to their
  basionym (*Guinardia delicatula* to *Rhizosolenia delicatula*), so following the redirect would not have
  been an improvement.

Known differences and limits:

- WoRMS was read on 27 December 2026; reference [1] of the paper cites it as accessed on 4 May 2026. Part of
  the 19 differences, the five rows of the last kind above at least, may be changes of WoRMS between the two
  dates.
- The `ecotaxa_ID` column of the paper's table is not EcoTaxa's present id space (KI-35): the 16 values that
  exist name unrelated taxa (239 is Coriobacteriaceae, on 35 rows), so the tool compares an EcoTaxa lineage only
  when the id names the row's own taxon, which happens on no row. The table holds no EcoTaxa lineage either.
  Footnote 2 therefore stays unchecked.
- The second half of the rule, "otherwise, the original annotation was retained", is not this tool's subject;
  `pz_paper stats` checks it (`proposed_label_rule.csv`, and a row of `differences.csv`): 48 of the 192 labels
  without a lineage kept their annotation.

## The experimental data: section 3.1

### Which image goes where

```bash
pz_paper splits
```

applies the protocol of section 3.1 to the plankton images, from the metadata alone, and writes a manifest
(`splits/splits.parquet`, one row per image with its position in the published dataset, its class and its
split; `manifest.json`; `labels.json`; `classes.csv`):

1. the class of an image is its lineage: the ranks it has, Kingdom to Species, joined by a space;
2. GlobalUVP5, PlanktoScope, PlanktonSet 1.0 and SYKE-IFCB-2022 are set aside whole (`holdout`, Appendix C
   and Table 7); among them, the images whose class no training image has form `holdout_unseen` (Experiment 2,
   Table 3);
3. the other eleven sources are split 60/20/20 into `train`, `validation` and `test`, stratified by source and
   by class (Experiment 1, Table 2).

Step 3 is the split of `gen_planktonzilla_only_plankton.py`, reproduced decision for decision: the same
draws from the same generator with the same seed, without the library's pass over the label column, which
takes about six minutes for this split. Tests compare the two row by row, also through
`Dataset.train_test_split` itself. Step 2 is in no published script; the number of training images in the
authors' launcher (in the table below) fits a split without the four sources.

The script has one rule the paper does not state: a class with fewer than five images in a source is not
split and stays whole in training. At the pinned revision that is 28 classes of a source and 50 images, and
it is why `train` has 381 classes where `validation` and `test` have 356. `pz_paper splits` prints the count.

| Split | Images here | Classes here | Paper |
| --- | --- | --- | --- |
| `train` | 1,754,438 | 381 | 1,771,611 images (the count in `scripts/train_clip.sh`) |
| `validation` | 584,789 | 356 | |
| `test` | 584,793 | 356 | |
| `holdout` | 824,869 | 379 | 821,211 images (Appendix C) |
| `holdout_unseen` | 111,490 | 216 | 113,089 images, 220 classes (section 3.1) |

The differences are those of the revision: the paper's experiments were run on an earlier state of the
dataset, with 385 in-domain classes, which the Hub no longer serves. The command prints whether the manifest
it wrote is the reference one (a digest of the row assignment, in `constants.REFERENCE_SPLIT`), so a rerun
on other versions of `datasets` or `numpy` cannot drift unnoticed.

Two deliberate departures from running the published script as it is: the four held-out sources are removed
before the split (the script would send about 495,000 of their images to training), and the 516 plankton
images that have no rank at all are left out (the script would make them a class named by the empty string;
`--keep-unlabelled` keeps them).

### The images

```bash
pz_paper materialize
```

copies the images of the manifest, with their class index, into `experiment/` as datasets that
`datasets.load_dataset` reads: the default configuration has `train`, `validation` and `test` (what `pz_train`
reads), the `holdout` configuration the four held-out sources, with a column that marks the unseen classes.
Images are copied as stored, never decoded. Only the row groups that hold plankton images are read (260 of
the 945, in 75 of the 189 shards), the pass can be interrupted and resumed, and each row's source, plankton
flag and lineage are compared with the manifest's before it is written, so a manifest of another revision
cannot be applied by mistake.

The copy reads 37.0 GB of the 91.2 GB of the dataset and writes about 29.7 GB; without the hold-out
(`--splits train validation test`), 30.1 GB and about 24.4 GB. One of these three alone also reads 30.1 GB:
their images lie in the same row groups. A row group of a published shard is read in
parts, never whole, so memory does not follow the largest one, which holds 1.55 GiB of images. From the Hub,
one worker peaked at 1.0 to 1.2 GiB on three published shards, the one with that row group among them, and
the default four (`--workers`) at 1.9 GiB on four of the most demanding shards read together. Of this,
0.9 GiB is there before the first image is read: the manifest of 3.7 million images, loaded and verified.
[What has been run](#what-has-been-run) has these runs.

On shards built for the purpose, with the rows and page sizes of published shards 91, 93 and 182, whose
images are the most unequal, and with a manifest of their own size, one worker peaked at 0.5 to 0.7 GiB from
local files and at 0.6 to 0.8 GiB through a remote file, and four at 1.3 to 1.7 GiB and 1.6 to 2.0 GiB. One
worker copied a third of a gigabyte a second from local files. From the Hub the network decides: here, 46 MB a
second with one worker and 88 MB a second with four. By the footers the whole copy is about 920 range
requests, none above 65 MiB; the four shards copied for real took 99 where the same count gives 93. A shard
whose read fails is read again, up to five times, and a run that stops is continued by the same command. When
the images of a shard cannot be written (a full disk, a quota, a file-size limit), the shard is not read again:
the command ends once the shards being read are done, names the shard and the directory, and leaves no file of
that shard.

`PZ_PAPER_DATA` (or `--out`) puts the result elsewhere, on a cluster's scratch file system for instance. The
training configuration finds the directory from the environment in the same order: `$PZ_PAPER_DATA`, else
`$PZ_PAPER_ROOT/experiment`, else `data/paper/experiment`. It does not see `--out` or `--root` given on a
`pz_paper` command line: after one of those, set the variable for the training job or give
`dataset.name=<directory>`. `--source <directory>` reads a local download of the dataset instead of the Hub.

### Shards for contrastive training

```bash
pz_paper export-clip
```

writes `clip/train/` and `clip/validation/` as WebDataset shards (an RGB JPEG and a caption, the lineage, per
image) with the `sizes.json` that lets `open_clip` size an epoch, and prints the one override that points
`pz_train_clip` at them, `shards_dir=<absolute directory>`, quoted for the shell and for Hydra. It is needed
only when the shards are not where the training presets look ([below](#the-clip-models-table-5)). One process
(`--workers` for more) wrote 680 images a second from the published images of four shards, whose images are
larger than most; the two splits hold 2,339,227.

## Training: Tables 5 and 6

### The CLIP models (Table 5)

The four models are one recipe started from four sets of weights. `configs/clip_pretrain/paper.yaml` holds the
recipe, with every value a run depends on written out, and each run is a member that adds its starting point
and the name of the released model:

| `clip_pretrain=` | Starts from | Run name |
| --- | --- | --- |
| `paper_vit_b16_openai` | `ViT-B-16`, weights `openai` | `CLIP-ViT-B-16.openai-pt.planktonzilla-pt` |
| `paper_vit_b16_bioclip` | `hf-hub:imageomics/bioclip` | `CLIP-ViT-B-16.bioclip-pt.planktonzilla-pt` |
| `paper_vit_l14_laion2b` | `ViT-L-14`, weights `laion2b_s32b_b82k` | `CLIP-ViT-L-14.laion2b-pt.planktonzilla-pt` |
| `paper_vit_l14_bioclip2` | `hf-hub:imageomics/bioclip-2` | `CLIP-ViT-L-14.bioclip2-pt.planktonzilla-pt` |

```bash
mkdir -p logs    # SLURM does not create the directory of its output file
sbatch <account, partition and QOS of your site> scripts/train_clip_paper.sh clip_pretrain=paper_vit_b16_openai
```

and the same line for the three other members. The script asks for the allocation of the authors' launcher (16
nodes of 4 GPUs, 15 hours), starts one process per GPU under `torchrun`, and gives each the batch size that
makes the global batch 16,384 on the allocation it got. Nothing in it belongs to a site: the options of yours
go on the `sbatch` line, which also overrides the allocation, and `PZ_ENV_SETUP=<file>` names a file to source
for the software environment. Its arguments are Hydra overrides of `configs/train_clip.yaml`. Without SLURM
the launch is, on 8 GPUs for instance,

```bash
torchrun --nproc_per_node=8 -m planktonzilla.clip_train.hydra_main \
    clip_pretrain=paper_vit_b16_openai clip_pretrain.batch_size=512 clip_pretrain.accum_freq=4 \
    tracking.use_wandb=true
```

`dry_run=true` prints the `open_clip_train` command a launch renders to and its global batch, says when the
launch would be refused for that batch or for a TensorBoard that is not installed and, for the two `hf-hub:`
members, whether the starting weights are in the Hugging Face cache. It starts nothing and downloads nothing.
From a login node:

```bash
WORLD_SIZE=64 pz_train_clip clip_pretrain=paper_vit_b16_openai dry_run=true
```

**The data.** The members read the shards where `pz_paper export-clip` writes them: `data/paper/clip`, or
`$PZ_PAPER_ROOT/clip` when that variable is set, for the job as for the export (set to nothing, it counts as
unset for both). `shards_dir=<directory>` names another place, and the export prints that override ready to
paste. A brace or a backslash in the path of the directory is escaped in the patterns; a path that holds `::`
is refused, by the export and by the launch, because `open_clip` reads it as the border between two patterns.
The two shard patterns and the two sample counts are taken from what the directory holds, and a launch stops
when that is not a finished export: no shards, a shard missing in the sequence, counts that are not those of
the files. `open_clip` itself skips a shard it cannot read with a warning and trains on the rest. An export of
the older `save_planktonzilla_for_clip.py` has the same shards and no `sizes.json`: give it
`clip_pretrain.train_num_samples=<n> clip_pretrain.val_num_samples=<n>`.

**The starting weights.** The script runs offline (`HF_HUB_OFFLINE=1`, as the authors' launcher), so the four
starting points have to be in the Hugging Face cache before the job. On a machine with network access:

```bash
python - <<'EOF'
import open_clip
for model, tag in (("ViT-B-16", "openai"), ("hf-hub:imageomics/bioclip", None),
                   ("ViT-L-14", "laion2b_s32b_b82k"), ("hf-hub:imageomics/bioclip-2", None)):
    open_clip.create_model(model, pretrained=tag, require_pretrained=True)
EOF
```

`require_pretrained=True` makes the snippet fail when a weights file did not arrive: for the two `hf-hub:`
models `open_clip` otherwise only warns and builds the model with random weights. It would do the same in the
job, so `pz_train_clip` asks for the weights file of such a model before it starts and refuses the launch when
the file cannot be read, unless the launch continues from a checkpoint. `HF_HUB_OFFLINE=0` in the environment
of `sbatch` lets the job download them instead. `wandb` writes locally and is uploaded afterwards with
`wandb sync`; `tracking.use_wandb=false tracking.use_tensorboard=true` logs to TensorBoard instead, once the
`tensorboard` package is installed in the environment of the job (`uv pip install tensorboard`): it is not a
dependency of the project, a plain `uv sync` removes it again, and `pz_train_clip` refuses the launch without
it.

**The global batch.** Table 5's 16,384 is what one optimizer step sees over all GPUs: processes ×
`clip_pretrain.batch_size` × `clip_pretrain.accum_freq`. `batch_size` is per GPU, so the same command on
another allocation would train another recipe without a word. The members fix the product
(`global_batch_size: 16384`), and a launch that gives another number stops before anything is loaded, each
process printing one line:

```text
error: This launch would train with a global batch of 2,048 (8 process(es) x batch_size 256 x accum_freq 1), and the
configuration fixes it at 16,384 (global_batch_size). On 8 process(es) use clip_pretrain.batch_size=2048
clip_pretrain.accum_freq=1, or, where 2048 images do not fit on a GPU, clip_pretrain.batch_size=256
clip_pretrain.accum_freq=8. global_batch_size=null removes the check, and trains another recipe.
```

The script derives the batch size per GPU from the allocation (512 on 32 GPUs, 2,048 on 8) and refuses a
number of GPUs that does not divide 16,384. `pz_train_clip` exits with 0, with 1 when `open_clip` refused to
start the run, and with 2 when the launch was refused before it (shards, global batch, starting weights of a
Hub repo that cannot be read, TensorBoard asked for and not installed).

**The recipe.**

| Table 5 | Key under `clip_pretrain` | Value |
| --- | --- | --- |
| Input size 224 × 224 | none: the architectures' own `vision_cfg.image_size` | 224 |
| Batch size 16,384 | `batch_size`, `accum_freq`, and the root key `global_batch_size` | 16384 = 64 × 256 × 1 |
| Learning rate 1 × 10⁻⁴ | `lr` | 1e-4 |
| Warm-up steps 1,000 | `warmup` | 1000 |
| Scheduler: cosine decay | `lr_scheduler` | cosine |
| Max epochs 100 | `epochs` | 100 |
| Weight decay 0.2 | `wd` | 0.2 |

What the paper does not give is written in the same file. From the authors' launcher where it sets it: seed 0,
4 loader workers per GPU, `local_loss`, `gather_with_grad`, `grad_checkpointing`, a checkpoint every 5 epochs.
As `open_clip` 3.3.0 defaults it otherwise: AdamW with β1 0.9 and, as upstream derives them from the spelling
of the model name, β2 0.98 and ε 1e-6 for the two `ViT-*` members, β2 0.999 and ε 1e-8 for the two `hf-hub:`
ones; mixed precision (`amp`); `RandomResizedCrop(224, scale=(0.9, 1.0))` as the only augmentation; validation
after every epoch.

**What a run writes.** `logs/<run name>/`: `params.txt` (every argument of the run), `out.log`,
`checkpoints/epoch_N.pt` for N = 5, 10, …, 100, and `checkpoints/results.jsonl`, one line of validation scores
per epoch. A checkpoint holds the weights and the optimizer state, about three times the size of the weights:
an estimated 1.8 GB each for ViT-B/16 (36 GB a run) and 5.1 GB for ViT-L/14 (103 GB a run). A launch whose run
directory exists is refused; `clip_pretrain.resume=latest` continues it from its last checkpoint.

**Selecting the checkpoint.** "Model selection is based on the highest Macro-F1 score on the validation set"
(section 3.1):

```bash
pz_select_clip_checkpoint logs/CLIP-ViT-B-16.openai-pt.planktonzilla-pt
```

prints the validation score of every saved epoch and names the one with the highest, the earliest on a tie.
The score, `val_f1`, is computed after each epoch on the whole validation split: an image is assigned to the
nearest of the distinct captions of the split (the lineages, 356 at most, without a prompt), and the F1 is the
macro average over those captions. It is a flat score over whole lineages, not the per-rank Macro-F1 of Tables
2 and 3. Only an epoch with a checkpoint can be selected, one in five; the command says so when a better epoch
was not saved.

**Exporting it.**

```bash
pz_export_clip logs/CLIP-ViT-B-16.openai-pt.planktonzilla-pt --out exported/CLIP-ViT-B-16.openai-pt.planktonzilla-pt
```

writes the selected epoch (`--epoch N` for another) as the released models are laid out:
`open_clip_config.json`, `open_clip_model.safetensors`, `open_clip_pytorch_model.bin`, tokenizer files, plus
`export_info.json` (run, epoch, its validation scores, library versions). The folder is read back and compared
with the checkpoint, tensor by tensor, before it is put in place.
`open_clip.create_model_and_transforms("local-dir:<folder>")` loads it, and so does the evaluation:

```bash
pz_paper evaluate --model pz-vit-b-16-openai --source local-dir:exported/CLIP-ViT-B-16.openai-pt.planktonzilla-pt \
    --out data/paper/evaluation_retrained
```

(`--out` keeps the scores of a retrained model apart from those of the released one.)

`--push-to-hub <repo id>` (with `--private`) uploads the folder; nothing is uploaded without it. The upload
comes after the export: when it fails the folder stays, complete, and `pz_export_clip` exits with 1 (2 is an
export that was refused, with nothing written) after naming the command that uploads the folder as it is,
`hf upload <repo id> <folder>`. `--no-tokenizer-files` leaves out the tokenizer files, which are read from
`openai/clip-vit-large-patch14` on the Hub and which `open_clip` does not need for these models. Which of them
are written depends on the installed `transformers`: 5.x writes two, the released folders have five. The
released repositories also hold a `README.md` and a `.gitattributes`, which the export does not write.

**Paper and here.**

| | Paper | Here |
| --- | --- | --- |
| Global batch | 16,384 on 64 H100 | 16,384, checked at launch on any allocation |
| Training images | 1,771,611 in the authors' launcher; "the 3.74M plankton samples from our defined training split" in the text | 1,754,438 (`train` of the pinned revision) |
| Optimizer steps per epoch, and in all | not given; 112 and 11,200 with the launcher's count | 108 and 10,800 |
| Warm-up of 1,000 steps | 8.9 epochs | 9.3 epochs |
| Validation images | not given | 584,789, scored on one GPU after each epoch |
| Selected epoch | not given | the best of the 20 saved ones by `val_f1` |
| `open_clip_config.json` | 532 bytes (ViT-B/16), 534 bytes (ViT-L/14) | identical, byte for byte, for the four members |
| Weight files | 598,516,980 and 598,599,907 bytes (ViT-B/16); 1,710,517,724 and 1,710,639,939 bytes (ViT-L/14) | the same sizes, for random weights of the two architectures |

**What is not settled.**

- No training was run here: the last two rows compare the format of an export, not weights. A re-training will
  not give the released weights bit for bit in any case: `open_clip` switches on TF32 and `cudnn.benchmark`,
  and the order of the samples depends on the number of processes and loader workers.
- The released ViT-L/14 LAION-2B model declares the OpenAI normalisation statistics, where the LAION-2B
  weights were trained with 0.5 / 0.5. The four members train with the statistics the released models declare;
  `"clip_pretrain.image_mean=[0.5,0.5,0.5]" "clip_pretrain.image_std=[0.5,0.5,0.5]"` trains the other reading.
- OpenAI's ViT-B/16 weights were trained with QuickGELU. The released model's configuration does not have it,
  and the member does not force it: `open_clip` 3.3.0 then builds the model with the standard GELU and warns.
  `clip_pretrain.force_quick_gelu=true` trains the other reading, and the export then writes it in the
  configuration.
- The only run directory the authors' evaluation notebook records ends in
  `lr_0.0001-b_512-j_4-p_amp/checkpoints/epoch_95.pt`: a batch of 512 per GPU, which gives 16,384 on 32 GPUs,
  not on the 64 of the paper, and epoch 95 for that model.
- "3.74M plankton samples from our defined training split": 3.74M is the whole plankton subset; its training
  split has 1.75M images.
- Validation over 584,789 images runs on one GPU while the others wait, after each of the 100 epochs. Its
  duration was not measured. `clip_pretrain.val_frequency=5` scores the saved epochs only, which is all the
  selection can use.

**The authors' launcher.** `scripts/train_clip.sh` is kept as it was. It is none of the paper's runs and does
not start as it is: it trains `EVA02-L-14` from random weights, changes to a separate `open_clip` checkout
(`$WORK/am/open_clip`), carries the account, partition and QOS of one cluster, reads the validation shards
from `val/` (the exporters write `validation/`) under the range of the training shards, hard-codes 1,771,611
training images, and exits 0 when `open_clip` refuses a run directory that exists.

### The supervised classifiers (Table 6)

The two classifiers are one recipe on two backbones. Each is the image tower of a CLIP model without the
projection that follows it, under one linear layer with an output per class; every layer is trained, with a
cross-entropy loss. `configs/training_arguments/paper_supervised.yaml` holds Table 6, and each run is a member
of `configs/experiment` that adds its backbone:

| `experiment=` | Tower, starting weights | Features into the head | Parameters with 381 classes | Key for `pz_paper` |
| --- | --- | --- | --- | --- |
| `paper_supervised_vit_b16` | `ViT-B-16`, `openai` | 768 | 86,092,413 | `supervised-vit-b-16` |
| `paper_supervised_vit_l14` | `ViT-L-14`, `laion2b_s32b_b82k` | 1,024 | 303,570,301 | `supervised-vit-l-14` |

```bash
pz_train experiment=paper_supervised_vit_b16
pz_train experiment=paper_supervised_vit_l14
```

Either command followed by `--cfg job --resolve` prints the configuration the run would use and starts nothing
(`output_dir` shows as `null` there: the run directory exists only for a started run).

**The data.** Both runs read the directory `pz_paper materialize` writes, and find it the way that command
does: `$PZ_PAPER_DATA` if it is set, else `$PZ_PAPER_ROOT/experiment`, else `data/paper/experiment` in the
repository. The variables have to be in the environment of the training job; one that is set to nothing counts
as unset, for both commands. `--root` and `--out` given on a `pz_paper` command line are not seen by
`pz_train`; `dataset.name=<directory>` names the directory instead:

```bash
PZ_PAPER_DATA=/scratch/experiment pz_train experiment=paper_supervised_vit_b16
pz_train experiment=paper_supervised_vit_b16 dataset.name=/scratch/experiment
```

A run trains on `train` (1,754,438 images), scores `validation` (584,789) after each epoch, and does not read
`test` unless `eval_test=true` is given. The classes are those the directory declares: 381 at the pinned
revision, where the authors' runs had 385 classes and 1,771,611 training images. On first use `datasets`
converts the Parquet files of the three splits to its Arrow cache (`HF_DATASETS_CACHE`): a second copy of
about their size, whose size and conversion time at full scale were not measured (on the synthetic dataset of
the check below, 0.82 of the Parquet files).

**The starting weights.** `open_clip` 3.3.0 takes them from the Hub on first use
(`timm/vit_base_patch16_clip_224.openai` and `laion/CLIP-ViT-L-14-laion2B-s32B-b82K`, both public) and from
the Hugging Face cache afterwards. On a node without network, cache them beforehand (the snippet of the
[CLIP section](#the-clip-models-table-5) fetches both tags) and set `HF_HUB_OFFLINE=1`. They were not
downloaded here.

**What a run writes.** `logs/train/runs/<date>_<time>_<SLURM job id, or local>/` in the repository;
`hydra.run.dir=<directory>` names another place. In it: `.hydra/` (the composed configuration, and in
`overrides.yaml` the overrides of the command line), `exec_time.log`, and after each epoch a
`checkpoint-<step>/` with `model.safetensors`, `preprocessor_config.json` (how the run prepares its images),
`trainer_state.json` and `training_args.bin`. Two checkpoints are kept, the best and the most recent (344 MB each
for ViT-B/16; 1.2 GB for ViT-L/14 by its parameter count).
`train.log` is written in the directory the command is started from. No tracker is on by default: the
validation scores of every epoch are in the `log_history` of the last checkpoint's `trainer_state.json`, and
the log ends with the validation scores of the model that was kept.

**The selected checkpoint.** "Model selection is based on the highest Macro-F1 score on the validation set"
(section 3.1). After each epoch the run scores the whole validation split and saves the weights; at the end it
reloads the epoch with the highest `eval_f1`, the earlier one on a tie, and records its directory as
`best_model_checkpoint` in the `trainer_state.json` of the last checkpoint. That checkpoint is the model of
the run: the run directory itself holds no weights, and `pz_paper evaluate --checkpoint <run directory>` reads
the record and loads it. If that checkpoint is not in the run directory, the command stops and names it.
`eval_f1` is the Macro-F1 over whole lineages, averaged over the classes that occur among the validation
labels or the predictions. It is a flat score, as the Species column of Table 2 is in the published procedure,
not one of the per-rank scores.

A checkpoint holds the weights and not the optimizer state (`save_only_model: true`), so a run that stops cannot
be continued exactly: to train the recipe of the paper, start it again from the beginning. Only a run that was
started with `training_arguments.save_only_model=false` can be resumed in full. Repeat its overrides, and add
`resume_from_ckpt_path=<run directory>/checkpoint-<step>`. Its checkpoints take about three times the space.

**GPUs, and what "batch size 64" means.** The presets read Table 6 as 64 images per optimizer step, over every
device and every process of a launch, and declare that number: `images_per_step: 64`. They are written for one
process on one GPU, with 64 images per device and no gradient accumulation. The `Trainer` multiplies the batch
per device by the GPUs a process sees, under `torchrun` every process draws its own batch, and gradient
accumulation adds several batches into one step. `pz_train` computes that product from the `Trainer`'s own
arguments (`train_batch_size` × `world_size` × `gradient_accumulation_steps`) and refuses a launch of a preset
that gives another number, before the dataset is prepared and the model built, as `pz_train_clip` refuses
another global batch. These launches give 64:

```bash
CUDA_VISIBLE_DEVICES=0 pz_train experiment=paper_supervised_vit_b16                              # one GPU of a machine that has several
pz_train experiment=paper_supervised_vit_b16 training_arguments.per_device_train_batch_size=16   # four GPUs, in one process or in four
pz_train experiment=paper_supervised_vit_b16 training_arguments.per_device_train_batch_size=16 \
    training_arguments.gradient_accumulation_steps=4   # one GPU that does not hold 64 images
```

A launch that gives another number stops with each factor and the batch per device that fits the allocation,
or the numbers of devices that can give 64 when this one cannot. Under a `torchrun` of two processes:

```text
ValueError: This launch would train with 128 images per optimizer step (per_device_train_batch_size 64 x 1 device(s) per process x 2 process(es) x gradient_accumulation_steps 1), and the configuration fixes it at 64 (images_per_step; the paper's presets declare the batch size of Table 6 there). On 1 device(s) per process x 2 process(es) with gradient_accumulation_steps 1, use training_arguments.per_device_train_batch_size=32. images_per_step=null removes the check, and trains another recipe.
```

`images_per_step=null` removes the check, and the run then trains with whatever the allocation gives. With a
preset, `training_arguments.auto_find_batch_size=true` is refused, because the `Trainer` would lower the batch
during the run, and so are `split_batches` and an accumulation given through
`training_arguments.accelerator_config`, which the count does not see. A run that does not train
(`training_arguments.do_train=false`) is not checked. Nor is any other experiment: none declares the key, and
`+images_per_step=<number>` adds it to one. The check is of a full step: the presets keep the last incomplete
batch of an epoch (`dataloader_drop_last` is false), so in one process the last step of an epoch sees the
images that remain.

At 64 images a step, an epoch is 27,414 steps and a run 548,280 (27,682 and 553,640 with the authors'
1,771,611 images); the warm-up of 1,000 steps is 0.18% of the run.

Whether the paper's runs saw 64 images a step cannot be told from what is published. `scripts/train.sh`, the
authors' launcher for this entry point, asks for 8 nodes of 4 H100 for four hours, starts 32 processes and
passes its arguments on. With the 16 images per process of the training defaults
(`configs/training_arguments/default.yaml`) that is 512 images a step and 3,461 steps an epoch; 64 images a
step would need 2 per process. A paper preset started under it without an override is refused, for 32 × 64 =
2,048 images a step, and told the batch that fits the 32 processes:
`training_arguments.per_device_train_batch_size=2`. The launcher is kept as it was, and no command of this
guide uses it. A launch over several processes should also give all of them one `hydra.run.dir`, because each
resolves the date and time of the default directory itself. This paragraph is read from the launcher, the
configuration and the `Trainer` of transformers 5.27.1. The launcher was not run. The refusal was: in the test
suite with the 32 processes simulated, and under a real `torchrun` of two processes on a CPU (below).

**Table 6 and the presets.**

| Table 6, both models | Key | Value |
| --- | --- | --- |
| Input size 224 × 224 | `img_size`, which the resize of the transform reads | 224 |
| Batch size 64 | `images_per_step`, the images of an optimizer step over the whole launch; `training_arguments.per_device_train_batch_size`, `gradient_accumulation_steps` | 64; 64 on one GPU, 1 |
| Learning rate 1 × 10⁻⁴ | `training_arguments.learning_rate` | 1e-4 |
| Warm-up steps 1000 | `training_arguments.warmup_steps` | 1000 |
| Scheduler: cosine decay | `training_arguments.lr_scheduler_type` | cosine |
| Max epochs 20 | `training_arguments.num_train_epochs` | 20 |
| Weight decay 0.2 | `training_arguments.weight_decay` | 0.2 |

The file repeats the values it shares with the training defaults, so that the record of the paper's run does
not move when a default does, and `tests/test_paper_supervised_configs.py` compares both members with the
table, down to the arguments the `Trainer` receives. `images_per_step` is declared in the two experiment
files, and `tests/test_paper_supervised_batch.py` tests the check that reads it, on simulated allocations.

**What the paper does not state.** Table 6 and four sentences of section 3.1 are all it gives for these runs.
The presets pin the rest:

| Choice | In the presets | Why this value |
| --- | --- | --- |
| Starting weights | OpenAI's CLIP ViT-B/16; the LAION-2B CLIP ViT-L/14 (`laion2b_s32b_b82k`, the only LAION-2B weights `open_clip` has for that architecture) | Table 2 lists the classifiers under "OpenAI + Planktonzilla-17M" and "LAION-2B + Planktonzilla-17M". The other reading, a start from the Planktonzilla CLIP models, has no configuration. |
| Activation of the OpenAI tower | QuickGELU | those weights were trained with it, and `ClipClassifier` forces it for the `openai` tag. The CLIP fine-tuning from the same weights does not ([above](#the-clip-models-table-5)). |
| Head, trained layers | one linear layer on the tower's output before the CLIP projection; nothing frozen | `head_type: linear`, `freeze_backbone: false`, the training defaults |
| Loss | cross-entropy (`CrossEntropyLossHF`), `label_smoothing` 0, no class weights | "supervised models are trained using a cross-entropy loss" |
| Numeric precision | `fp16` | the training default when the paper's runs were made (the `precision` key came in August 2026; its default, `auto`, asks for bf16 on an H100). The presets ask for fp16 with the key and in `training_arguments`: to train in another precision, change both |
| Optimizer | AdamW, β 0.9 and 0.999, ε 1e-8 | the `Trainer`'s default |
| What the weight decay applies to | every weight matrix, the patch embedding and the head included, and the class and position embeddings; not the biases nor the LayerNorm parameters (ViT-B/16: 85,969,152 parameters decayed, 123,261 not) | the `Trainer`'s grouping |
| Schedule | linear warm-up over the 1,000 steps, then a half cosine to zero at the last step | the `Trainer`'s `cosine` |
| Gradient clipping | norm 1.0 | the training default |
| Batch | 64 images per optimizer step over every device and process (`images_per_step`, checked at launch); 64 per device on one GPU | see above |
| Augmentation | none | the training default |
| Preprocessing | resize to 224 × 224 without keeping the aspect ratio and without a crop (bilinear, antialiased), then normalisation with mean 0.481, 0.458, 0.408 and standard deviation 0.269, 0.261, 0.276, for both models | the dataset configuration of the repository. These are OpenAI's CLIP statistics rounded; `open_clip` declares 0.5 and 0.5 for the LAION-2B weights. |
| Seed | `seed` and `data_seed` 42; `deterministic: false` | the training default |
| Evaluation batch | 64 per device | set beside the training batch |
| Data loading | 4 workers per process, a new order each epoch, the last incomplete batch kept | the training defaults |
| Evaluation and saving | once an epoch, on the whole validation split | the selection needs it |

**Evaluating a trained classifier.**

```bash
pz_paper evaluate --model supervised-vit-b-16 --checkpoint <run directory>
pz_paper evaluate --model supervised-vit-l-14 --checkpoint <run directory>
pz_paper tables
```

`--checkpoint` takes the run directory, one of its `checkpoint-<step>` directories, or a weights file; given
the run directory, the checkpoint the run recorded as its best is loaded. The model is rebuilt by the training
code from the preset, the weights are loaded with every key required to match, and the model is run over
`test` with the preprocessing of the run. A prediction is the largest logit over the classes the model was
trained on ("predictions are obtained via softmax over class logits", section 3.1); the feature stored beside
it is the input of the head, which is what Figure 4 draws. The results are
`evaluation/supervised-vit-b-16/test.npz`, `embed.json` and `scores.json`. A classifier has the "Standard" row
of Table 2 and no row in Tables 3 and 7, so the hold-out is not read. The training and the validation images
are not shown to the model either, but they have to be there: the first time, `datasets` converts them together
with those of `test`. For the test images alone, `pz_paper materialize --splits test --out <directory>` writes a
directory of their own, which `--data <directory>` evaluates; that copy takes a fifth of the disk and
[reads as much](#the-images) of the published dataset as the one of the three splits.

Rebuilding the model builds it as training did, starting weights included, before the trained weights replace
them: the starting weights have to be in the cache, or the Hub reachable. The presets are read from `configs/`
of the checkout the package is installed from, as `uv sync` installs it.

`--override KEY=VALUE` (repeatable) repeats a Hydra override the run was started with, when the override
changes the model or the images it is given: another `img_size`, another transform, another architecture. The
run directory lists the overrides of its command line in `.hydra/overrides.yaml`. Those that only change the
optimisation (batch size, epochs, workers) need not be repeated, and a run started with one of the two
commands above needs none.

**Run time.** Appendix B: "individual supervised baseline runs took 2 to 3.5 hours, while training the
CLIP-based models required 10 to 15 hours per run. In total, accounting for all configurations, the overall
training process took approximately 55 hours using 64× NVIDIA H100 GPUs." The paper does not say how many of
those GPUs a supervised run had; the authors' launcher asks for 32, with a limit of four hours. Twenty epochs
over 1,771,611 images in 2 to 3.5 hours are 2,800 to 4,900 images a second, the validation passes not counted.
Nothing was timed here: there was no GPU.

**What was run here.** A check that the path works from a preset to a row of Table 2, not a reproduction of a
number. On a CPU: the ViT-B/16 preset with its architecture at real size and random weights in place of
OpenAI's (`model._args_=[ViT-B-16-quickgelu,'']`, nothing is downloaded), for one epoch on a synthetic dataset
laid out as `pz_paper materialize` writes it (10 in-domain classes; 130 training, 40 validation and 40 test
images):

```bash
PZ_PAPER_DATA=<synthetic dataset> HF_HUB_OFFLINE=1 WANDB_MODE=disabled \
pz_train experiment=paper_supervised_vit_b16 "model._args_=[ViT-B-16-quickgelu,'']" precision=fp32 eval_test=true \
    training_arguments.num_train_epochs=1 training_arguments.warmup_steps=2 \
    images_per_step=null training_arguments.per_device_train_batch_size=8 training_arguments.per_device_eval_batch_size=8 \
    training_arguments.dataloader_num_workers=0 training_arguments.dataloader_persistent_workers=false \
    training_arguments.dataloader_pin_memory=false extras.print_config=false extras.enforce_tags=false \
    hydra.run.dir=<run directory>
pz_paper evaluate --model supervised-vit-b-16 --data <synthetic dataset> --out <evaluation directory> \
    --checkpoint <run directory> --override "model._args_=[ViT-B-16-quickgelu,'']" \
    --device cpu --batch-size 16 --num-workers 0
pz_paper tables --evaluation <evaluation directory>
```

(run as `python -m planktonzilla.train` and `python -m planktonzilla.paper.cli`, the modules behind the two
commands; `precision=fp32` because the presets' fp16 is for a GPU; `images_per_step=null` because 8 images a
step are not the presets' 64, and the command is refused without it.)

| Step | Result |
| --- | --- |
| Training | 17 optimizer steps, 58 s (68 s for the command); `checkpoint-17`, 343 MB, recorded as the best, validation Macro-F1 0.043 |
| Test score the training run printed (`eval_test=true`) | Macro-F1 0.046364 over the 40 test images |
| `pz_paper evaluate` | 17 s; Kingdom to Species: 0.264, 0.153, 0.153, 0.080, 0.080, 0.080, 0.046. The Species value, 0.046364, is the training run's test score, computed by other code from the checkpoint read back from disk. |
| `pz_paper tables` | the row "Standard, ViT-B/16 supervised classifier" of Table 2 filled, beside the paper's 0.979 to 0.867; 7 of the 84 cells of the table evaluated |

The scores are those of a randomly initialised model after 17 steps. They show that the checkpoint a run
selects is the one the evaluation loads, and that both compute the same Macro-F1; they say nothing about
Table 2. A run of three epochs (536 s) had two epochs with the same best validation score and kept the
earlier; the evaluation code, given a checkpoint and the validation split, returned the `eval_f1` the
`Trainer` had logged for it. Both models were also built at real size from their presets with random weights
and given one image: 768 and 1,024 features, 381 logits.

The check of the batch was also run for real, under `torchrun` with two processes, on the same CPU, dataset
and random weights. `training_arguments.use_cpu=true` is what makes the two processes one launch for the
`Trainer` on a machine without a GPU: without it, the arguments of each process report a launch of one
process, and each passes the check on its own.

```bash
HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=2 \
python -m torch.distributed.run --nproc_per_node=2 planktonzilla/train.py experiment=paper_supervised_vit_b16 \
    dataset.name=<synthetic dataset> "model._args_=[ViT-B-16-quickgelu,'']" precision=fp32 \
    +training_arguments.use_cpu=true extras.print_config=false 'hydra.run.dir=<directory>/rank${oc.env:RANK}'
```

| Launch | Result |
| --- | --- |
| as above | refused on both ranks, 0.02 s to 0.25 s after `train` started and before any line about the dataset or the model: 128 images per optimizer step (64 × 1 device × 2 processes × 1) against 64, with `training_arguments.per_device_train_batch_size=32` as the batch that fits. The command took 10 s to 16 s. |
| with that override, `freeze_backbone=true`, `training_arguments.max_steps=2`, no evaluation and no checkpoint | accepted on both ranks (32 × 1 × 2 × 1), then two optimizer steps of the head. The `Trainer` logged "Instantaneous batch size per device = 32" and "Total train batch size (w. parallel, distributed & accumulation) = 64". 27 s and 37 s, in two runs. |
| with `training_arguments.per_device_train_batch_size=4 training_arguments.gradient_accumulation_steps=8`, `training_arguments.max_steps=1`, no evaluation and no checkpoint | accepted on both ranks (4 × 1 × 2 × 8), then one optimizer step of the whole model, 85,807,114 parameters, with the same total logged. 44 s; 28 s with 8 images per process and 4 batches accumulated. |

No evaluation and no checkpoint are
`training_arguments.eval_strategy=no training_arguments.save_strategy=no training_arguments.load_best_model_at_end=false training_arguments.do_eval=false`.
The accepted launches also had the three data-loading overrides of the command further up, and
`+training_arguments.log_level=info training_arguments.logging_strategy=steps`, which make the `Trainer` print
its batch sizes and each step. Each rank was given its own run directory here, to keep the two outputs apart.
The whole model was not trained at 32 images per process: one process took 2.6 GiB for a step at 8 images and
3.9 GiB at 16.

Not run: fp16 and a GPU, the starting weights, more than one process on GPUs, the data at full size, and any
training of the ViT-L/14 preset.

## Evaluation: Tables 2, 3 and 7

```bash
pz_paper models                      # the eight models and where each comes from
pz_paper evaluate --model clip       # the six CLIP models: features, predictions, scores
pz_paper evaluate --model supervised-vit-b-16 --checkpoint <output directory of its pz_train run>
pz_paper evaluate --model supervised-vit-l-14 --checkpoint <output directory of its pz_train run>
pz_paper tables                      # Tables 2, 3 and 7, beside the paper's numbers
```

`evaluate` is `embed` followed by `score`. `embed` runs the model and stores features and predictions under
`evaluation/<model>/`: a CLIP model over `test`, over `holdout` and over the training images, whose mean
feature the few-shot settings are centred on; a supervised classifier over `test` only, because its one row
is in Table 2. `score` computes the per-rank Macro-F1 of every setting from the stored arrays, without the
model. The two can be run apart. `--limit N` embeds the first images of each split only, for a smoke test:
the scores are then marked partial. `embed` records what it was run with in `embed.json` and does not mix
results: with another checkpoint, prompt, limit or copy of the data it refuses, unless `--overwrite` is given
or `--out` names another directory.

Scoring takes seconds for a classifier and longer where few-shot settings are scored: from the arrays the
authors stored, the test-split scores of the eight models of Table 2 took 107 to 161 s in all on three
threads, 20 few-shot runs over 590,532 images among them.

The memory `score` needs is set by the few-shot runs over the hold-out, the larger of the two sets: about
twice the features stored for the test split and the hold-out together. That is about 8 GiB for the models
whose features have 768 dimensions (BioCLIP 2 and the two ViT-L/14) and 5.5 GiB for those of 512 (BioCLIP and
the two ViT-B/16). Both are extrapolated: with synthetic features of 768 dimensions for 15% and 30% of the
rows of the two sets, `score` peaked at 1.5 and 2.6 GiB. Nothing was scored at the full size.

`tables` writes each table three times under `evaluation/tables/`: `tableN.md` with the paper's value in
parentheses beside every cell, `tableN.csv` and `tableN.tex` with the measured values alone. `comparison.csv`
holds every cell with both values and their difference, and `summary.csv` gives per table the cells
evaluated, the mean and the largest absolute difference, and the cells within 0.0005 of the paper's. The rows
of a partial run (`--limit`) carry a dagger in the Markdown and LaTeX forms and are flagged in the `partial`
column of the two other files.

Those two forms put the best values in bold by the paper's rule: at each rank the best model of a backbone
size, within a setting in Tables 3 and 7 and over the whole of Table 2. A measured value is marked only when
every model it is compared with has been evaluated on all the data. In the Markdown the paper's own values
carry the bold of the paper. The tables have the paper's eight models and no other: the scores of a model of
your own are in `evaluation/<model>/scores.json`.

### The protocol

The paper's text and the numbers it prints differ on three points. The stored outputs of the authors' runs
([below](#from-the-arrays-the-authors-stored)) settle what was done on the test split, and the defaults
follow it. They do not cover the hold-out, which is scored the same way: a choice of this reproduction
([listed with the others](#where-the-paper-and-the-published-artefacts-differ)).

- **Per-rank Macro-F1.** A lineage is truncated at the rank; an image whose lineage stops earlier keeps its
  shorter lineage as its class at that rank and is scored there. The Species column is therefore the flat
  Macro-F1 over all classes. The text says such images are "evaluated only at ranks for which a valid
  annotation is available"; `pz_paper score --mode strict` computes that reading instead: an image is scored
  at a rank only if its lineage reaches it, and the average runs over the taxa of the true labels at that
  rank. On the arrays the authors stored it moves the supervised ViT-B/16 by 0.000, +0.006, +0.010, +0.012,
  +0.020, +0.012 and −0.017 from Kingdom to Species (0.850 where the paper prints 0.867 at Species) and the
  ViT-L/14 by 0.000, +0.007, +0.008, +0.011, +0.022, +0.017 and −0.008; 590,532 images are scored at Kingdom
  and 35,203 at Species.
- **"Standard classification" of the CLIP models.** The four Planktonzilla CLIP rows of Table 2 are
  zero-shot predictions with the prompt `a photo of a {label}` over the lineages of the label space,
  restricted to the classes present in the test split. `--no-prompt` uses the bare lineage, which is what the
  models were trained on.
- **SimpleShot.** The support images are drawn from the evaluated split itself, the features are centred on
  the mean feature of the in-domain training split and L2-normalised, the class of a query is that of the
  nearest class mean, and a class with no image left after its supports has a prototype and no query. Seeds
  0, 7, 25, 42 and 100; the tables give the mean over them.

Tables 3 and 7 print the same 126 numbers under captions that describe two evaluations (the 113,089 images
of the unseen classes, the 821,211 images of the whole hold-out). An evaluation computes both.
`pz_paper score --average per_dataset` scores each held-out source apart and averages, as "average ... across
test datasets" may mean, where the default pools the images.

The other readings are scored from the features `embed` stored, without a GPU, and printed by `tables` with
the same option:

```bash
pz_paper score --model clip --mode strict             # or --average per_dataset
pz_paper tables --mode strict                         # writes evaluation/tables_strict_pooled/
```

`tables` prints scores and computes none. When no model has scores of the mode or the average asked for, and
some have others, it writes nothing and says how to compute them. Where nothing was scored at all, it writes
the tables with every row empty.

## Figure 4

```bash
pz_paper embed --model supervised-vit-b-16 --checkpoint <output directory of its pz_train run>
pz_paper figure4
```

Figure 4 is a t-SNE map of the features the supervised ViT-B/16 classifier gives the test images of the
Kingdom Chromista, drawn three times: coloured by phylum, then by order within the Bacillariophyceae, then by
species within the genus *Chaetoceros*. All three panels show one embedding. As in the notebook that drew
it: openTSNE, perplexity 5, PCA initialisation; categories take the `tab20` colours in their order of first
appearance in the test split; a panel draws the images that have the rank it is coloured by.

The command writes the figure (`figures/figure4.png`; `--out a.png b.pdf` for other files), the embedding
(`figure4_embedding.npz`; `--embedding` redraws from it without recomputing), the number of images per
category (`figure4_categories.csv`) and a summary (`figure4.json`). It reads the features
(`evaluation/supervised-vit-b-16/test.npz`) and the split manifest beside the images (`experiment/manifest/`),
not the images: a copy of the two is enough to draw it on another machine.

On the test split of the pinned revision the panels hold:

| Panel | Images of the taxon | Drawn (have the rank) | Categories |
| --- | --- | --- | --- |
| Phylum of Chromista | 203,741 | 195,817 | 9 |
| Order of Bacillariophyceae | 128,856 | 115,280 | 21 |
| Species of Chaetoceros | 13,986 | 775 | 8 |

The published figure has seven *Chaetoceros* species; the pinned revision has an eighth (*C. diversus*, two
test images).

The embedding of the 200,000 points takes about four minutes with openTSNE on two threads. Without openTSNE
the command falls back to scikit-learn's t-SNE, which is several times slower; `--max-samples 20000` then
embeds a stratified subset in which every class keeps at least 20 images (two minutes).

The positions are a function of the seed and of the number of threads: `--seed` (42) and `--n-jobs` (every
core unless given; `figure4.json` and the stored embedding record the number used). The same two numbers give
the same positions again on the same type of processor, whatever its number of cores, with the same versions
of the libraries. The notebook's function sets no seed and takes 96 threads by default, and the notebook keeps
no output of it, so the published picture cannot be had point for point; with a PCA initialisation its islands
come out at the same places. With the seed kept and four threads in place of two, on the features the authors
stored, openTSNE keeps the islands and moves the points by 7 units at the median, on a map 200 units wide;
with two threads and the arithmetic of another type of processor (OpenBLAS told to use its kernels for
Haswell), by 1.4 units. With scikit-learn they move as well, and how far depends on the data, their shape and
the processor: between one thread and two, 20,000 synthetic points of 768 features moved by 0 to 11 units at
the median, and 12,000 of 1,024, the width of the ViT-L/14 classifier, by 9 to 15.

## From the arrays the authors stored

The authors stored the predictions of the eight models on the in-domain test split, and image features, as
`.npz` and `.npy` files. The committed notebook (`notebooks/01. Metrics_paper.ipynb`) reads those of the six
CLIP models and writes those of two, the other four being commented out in its list; it also defines the
functions that do the same for the supervised classifiers and that draw Figure 4, and calls neither. The files
are not public. For whoever holds them, these commands recompute the paper's elements from them without a GPU:

```bash
pz_paper cached --cache <directory of the stored arrays>          # Table 2
pz_paper figure4 --features <directory>/ViT-B-16-CLF.npz          # Figure 4
```

The class indices of those arrays are the ones of the dataset the authors trained on, which had 385 classes.
Its class names are not shipped with this package. They are the `label_names` in `config.json` of the gated
model
[`project-oceania/timm-eva02-large-m38m-ft-planktonzilla`](https://huggingface.co/project-oceania/timm-eva02-large-m38m-ft-planktonzilla),
a classifier with the same label space, read at commit `74a7b77cc9f4596ade56be6ab5c6e04fa12f8a1d`. The three
commands that read stored arrays (`cached`, `score-arrays`, `figure4 --features`) take the names, in this
order, from `--class-names FILE`, from the file the environment variable `PZ_PAPER_CLASS_NAMES` names, and
otherwise from the Hub. The last needs access to the model, which its owners grant on its page, and a login
(`hf auth login` or `HF_TOKEN`); the file is fetched once and read from the Hub cache afterwards. A file of
names is a JSON list, a JSON object with a `label_names` or a `names` list (the model's `config.json` as
downloaded is one), or text with one name per line. Without access and without a file the commands stop with a
message that says so; `cached` asks for the names only once it has found arrays to score.

`pz_paper score-arrays` scores the arrays of one model given file by file, with the same default for the
class names.

## Where the paper and the published artefacts differ

`pz_paper stats` writes the list for section 2 (`statistics/differences.csv`). In short:

**The dataset (section 2).**

- FlowCAMNet has 301,247 images and 93 labels; Tables 1 and 8 print 141K and 38. The printed Images column
  adds up to 17.24M, the text says 17.4M, the dataset has 17,404,047.
- "Thirteen imaging systems": Table 1 names twelve distinct instruments (the IFCB for three sources, the
  ZooScan for two); the dataset card on the Hub lists thirteen.
- Plankton images: 3,749,405, which the paper gives as 3.74M. Plankton classes: 597 distinct lineages (601
  distinct proposed labels); the paper says 602 in the abstract and in section 2.1, and 604 in the
  contributions. Species-level classes: 198; the paper says 201, which is what the dataset has with the
  species names of the earlier taxonomy ([above](#equations-1-to-5-and-figure-2)).
- Taxa per rank: 5 / 29 / 61 / 151 / 235 / 284 / 198 here; 5 / 29 / 62 / 155 / 242 / 289 / 201 in section 2.2.
- Section 2.2 says that the taxonomic coverage of ISIISNet, JEDI-Oceans, SYKE-ZooScan-2024, PlanktonSet 1.0
  and ZooCAMNet "is zero at the species rank". It is for three of them. JEDI-Oceans has 0.0204 (4,827 of its
  236,945 plankton images with a lineage, all *Noctiluca scintillans*) and ZooCAMNet 0.0052 (4,515 of
  861,441, all *Diatoma tenuis*); the coverage panel of the paper's own Figure 2 shows both cells above zero.
- 516 plankton images under four labels have no lineage at all (`spore` and `zooplankton` of WHOI,
  `unknown_plankton` of Zoolake, one `Eukaryota` of GlobalUVP5); the text says only non-plankton labels lack
  one.
- Section 2.1 says that a label without a valid lineage kept its original annotation. Of the 192 such labels,
  48 did (8,869,204 images). The other 144 (4,700,385 images, 27% of the dataset) were given one of 21 other
  names. The four with the most images are `other` (given to 34 labels), `bad focus` (6), `detritus` (16) and
  `marine snow` (8).
- The flags `plankton`, `root_class` and `qualifier` are columns of the taxonomy table. The step that set
  them, which section 2.1 describes as EcoTaxa metadata for some sources and curation by experts for the
  others, is in no code of the repository and cannot be run again. The dataset has no column for the
  viability the section mentions: a living object is one whose `root_class` is `living`.
- In the published dataset (a build differs, KI-42), `Temperature` and `Humidity` are filled for WHOI alone, from the header of each IFCB sample bin: readings
  the instrument records with the bin. Table 4 describes the first as "Water temperature at sampling
  location"; its values run from −65.5 to 94.6, 41,922 of them below −2 and 4,948 above 35. The text of
  section 2.1 calls the sixth variable salinity, which exists in no column. Position is known for 74.6% of the
  images, depth for 74.0%, the two readings for 20.3%.
- Table 8 gives a licence other than the one this repository records for 7 of the 15 sources: CC-BY-NC-4.0
  where the repository has CC-BY-4.0 (GlobalUVP5Net, ZooCAMNet, MedPlanktonSet, SYKE-IFCB-2022,
  SYKE-ZooScan-2024) or `other` (PlanktonSet 1.0), and CC-BY-4.0 where it has CC0-1.0 (Zoolake).
- Appendix D releases the aggregate under CC-BY-NC-4.0. The dataset card on the Hub declares `license: other`
  and, with the `LICENSE.md` beside it, gives the aggregate no single licence: every image keeps the licence
  of its source, the project's own contributions are under CC BY 4.0 and, by `LICENSE.md`, the compilation
  under CC0 1.0.
- Table 4 lists 22 features; the published dataset has six more (five taxon identifiers and `timestamp`). Its
  example values `whoi-plankton` and `artifact` are `whoi` and `artefact` in the dataset.
- Figure 2 was drawn from a taxonomy slightly older than the published revision: 73 to 95 of the 105 cells of
  a panel fall in the colour bin of the published figure, 94 to 98 within one bin
  ([above](#equations-1-to-5-and-figure-2)).
- Figure 3 counts label mappings. The taxonomy table has 1,231, three of them without an image in the published
  dataset, and the figure was drawn from an earlier state of that table ([above](#figure-3)).
- The taxonomy of the published dataset is the table as it was before the curation of 2026-12-12, not the
  table at the head of the repository, which labels 364 of the 1,482 classes otherwise
  ([above](#building-the-composite-from-its-sources)).
- Section 2.1 presents the geo-environmental metadata as retrieved from EcoTaxa, the IFCB dashboard and JEDI.
  EcoTaxa answered 404 for all 56 published object ids sampled in December 2026: it has renumbered its objects,
  and a rebuild reaches them through its `migrated_ids` map.
- The lineages were retrieved from WoRMS "using the original annotations": WoRMS matches 819 of the 1,293
  annotations that have a lineage as they are written (793 as one record, 26 as homonyms); 474, among them all
  those of JEDI-Oceans and all but one of PlanktonSet 1.0, are not names it knows.
- 19 of the 1,293 lineages differ from the WoRMS classification of the AphiaID they cite, and 13 proposed
  labels are not the deepest rank of that record; on the table's own lineage the deepest-rank rule holds
  everywhere.
- Footnote 2 cannot be checked: the table holds no EcoTaxa lineage, and 16 of its 263 `ecotaxa_ID` values exist
  in EcoTaxa, none for the taxon of its row.

**The experiments (section 3).**

- Training images: 1,754,438 here; the authors' runs had 1,771,611, on 385 classes where the published
  revision gives 381.
- Hold-out: 824,869 images here, 821,211 in Appendix C. Unseen classes: 216 with 111,490 images here, 220
  with 113,089 in section 3.1.
- Section 3.1 says the CLIP models are trained "on the 3.74M plankton samples from our defined training
  split"; 3.74M is the whole plankton subset, of which the training split is 1.75M.
- An epoch of the CLIP runs is 108 optimizer steps here and 112 with the authors' count of training images:
  10,800 steps in all where their runs had 11,200, and a warm-up of 9.3 epochs instead of 8.9.
- Table 7 prints the numbers of Table 3.
- The title page and Appendix D say that the models are publicly available. The four CLIP models are on the
  Hub behind an access request, and the two supervised classifiers are not published: their rows of Table 2,
  and Figure 4, can be computed only after the training of this guide, or from the arrays the authors stored.
- The evaluation keeps, at every rank, the images whose lineage stops above it; the text says they are left out.
- The "standard classification" rows of the CLIP models are prompted zero-shot predictions.
- Figure 4's caption calls the Bacillariophyceae a phylum; they are the class its second panel is restricted
  to. The published figure has seven *Chaetoceros* species, the pinned revision eight.

**Not stated in the paper, fixed here by a documented choice.** Each choice is commented where it is made.

- The CLIP runs (`configs/clip_pretrain/paper*.yaml`): Adam's β2 and ε, the numeric precision, the
  augmentation, QuickGELU for the OpenAI start, the normalisation statistics of the LAION-2B run, the number
  of GPUs behind the global batch, and the selection among the saved epochs only.
- The supervised runs (`configs/training_arguments/paper_supervised.yaml`,
  `configs/experiment/paper_supervised_vit_*.yaml`): the starting weights and QuickGELU for the OpenAI tower,
  the head, the numeric precision, the optimizer and what its weight decay applies to, the gradient clipping,
  the absence of augmentation, the resize and the normalisation statistics, the seed, and whether "batch size
  64" is per device or global ([above](#the-supervised-classifiers-table-6)).
- The split (`planktonzilla/paper/splits.py`): how the four held-out sources are kept out, which no published
  script does, and what happens to the 516 plankton images without a lineage. That a class with fewer than
  five images in a source stays whole in training is the published script's rule, kept as it is.
- The evaluation of the hold-out (`planktonzilla/paper/evaluation.py`): the authors' notebook scores the test
  split only, and no stored output covers the held-out sources. Tables 3 and 7 are computed by applying its
  procedure to them: zero-shot among the 216 unseen classes for Table 3 and among the 379 classes present in
  the hold-out for Table 7 (among those of each source with `--average per_dataset`), with the same prompt,
  supports drawn from the evaluated images, features centred on the mean of the in-domain training split, and
  the four sources pooled.
- Figure 4 (`planktonzilla/paper/tsne.py`): the seed of the t-SNE, which the notebook did not set, and the
  number of threads, on which the positions depend as well: every core unless `--n-jobs` says otherwise.

## What has been run

The commands of this guide were written and checked on a machine with four cores and no GPU, in December
2026. This is what was run there, and what was not.

**Run on the published dataset.**

| Step | Result |
| --- | --- |
| `pz_paper metadata`, without a token | 2 min 45 s; 79 s for the same copy made through the library, which counted 1,134 range requests and 0.25 GB over the network; 136 MB kept, the same 189 files each time. In two earlier runs the Hub answered 429 to two and to five requests, and the command waited and went on |
| `pz_paper stats`, `diversity`, `figure1`, `figure3` on that copy | 2 to 6 s each, under 300 MB of memory; the numbers of this guide |
| `pz_paper splits` on that copy | 8 to 11 s, 1.5 GB of memory; the manifest is the reference one (`constants.REFERENCE_SPLIT`) |
| `pz_paper materialize --workers 1 --max-shards 1`, without a token | the first shard: 92,085 hold-out images, 0.50 GB read and 0.38 GB written in 15 s, 1.1 GiB of memory |
| The same copy of chosen shards (the function behind the command, its list of shards reordered): 83, then 93, then 83, 91, 93 and 182 with four workers | 211,916 images in the last, which are the manifest's for those shards (88,096 for training, 29,192 for validation, 29,259 for test, 65,369 held out); 4.85 GB read in 55 s with 99 range requests, none refused; 1.0, 1.2 and 1.9 GiB of memory. Shard 93, with the row group of 1.55 GiB, took 58 s alone. The row groups written hold 64 MiB at most. 50,565 images of three row groups were read again from the Hub and compared with the copy: the same bytes, row for row |
| `pz_paper export-clip` on that partial copy | 117,288 images in 119 shards, one process, 172 s; the counts agree with `sizes.json`, the images decode, the captions are the lineages |
| `pz_train experiment=paper_supervised_vit_b16` on that partial copy, on the CPU, with random weights | three optimizer steps at 8 images: 381 classes, 86,092,413 parameters, 88,096 training images found |
| `pz_paper evaluate --model bioclip` and `--model pz-vit-b-16-bioclip` with `--limit 1000 --device cpu` on that partial copy, then `pz_paper tables` | 268 s and 493 s, 2.9 GiB of memory. A thousand images of each split, of few classes: no number of the paper, and the tables mark the rows as partial. On those test images the released model scores 0.881 at the species rank in zero-shot and BioCLIP 0.105; the paper's values on the whole split are 0.734 and 0.004 |
| `pz_paper figure4 --model pz-vit-b-16-bioclip` on the test features of that evaluation | 67 s, 0.9 GiB: 976 of the 1,000 images are Chromista, of three phyla that the first panel shows apart; the third panel is empty, since none of them is a *Chaetoceros*. A check that the command reads what `embed` writes, not Figure 4 |
| `pz_sankey --dataset-repo … --revision …` | 17,404,047 images counted from 6.2 MB of the 91 GB, byte for byte the `samples.json` of the repository |
| The frozen taxonomy table against the published labels | 0 of the 1,482 classes differ, in 16 columns |
| `pz_worms_lineage` | the report of this guide, from the stored answers; the harvest itself was run once, 799 requests in 24 minutes |
| `pz_planktonzilla --config-name planktonzilla_paper dry_run=true` | exit 0, 15 of 21 sources, nothing written |

**Run on stand-ins.**

- In the test suite, on a small synthetic dataset: `pz_paper metadata`, `splits`, `materialize` and
  `export-clip` chained as commands; the functions behind `embed` and `score` with stub models; `tables` and
  `figure4` on scores and features written for them. The commands `embed`, `score` and `evaluate` are tested
  for what they ask of those functions, and are not run on a model there.
- `pz_paper materialize` on shards built for the purpose, with the rows and page sizes of published shards
  91, 93 and 182 and noise for images, and on one with a row group of 2.3 GiB: every image copied was read
  back and found to be the image of its row (92,085, 92,085, 36,976 and 29,000 images), from local files and
  through a remote-style file. The figures of [the images](#the-images) that are not from the Hub are from
  these runs.
- The CLIP path: the four members composed and rendered against `open_clip_train`'s own parser; the
  global-batch check, also under a two-process `torchrun` (that check alone: upstream does not train there
  without GPUs); the refusal of a `hf-hub:` member whose weights file is not in an offline cache; the dry run;
  the launcher against stand-ins for `srun` and `scontrol`. On CPU, in one process, in the test suite: a paper
  member on a toy model and toy shards for two epochs with validation, then the selection, the export, and the
  reload with identical tensors. The export at real size with random weights gives the released configurations
  byte for byte and weight files of the released sizes.
- The supervised path: in the test suite, the two presets composed and compared with Table 6 down to the
  `Trainer`'s arguments, the check of the images per optimizer step on simulated allocations, and the
  evaluation of a classifier with small models. Outside it, on a CPU: both models built at real size with
  random weights (86,092,413 and 303,570,301 parameters for 381 classes), and the ViT-B/16 preset trained for
  one epoch on a synthetic dataset of 130 images, then `pz_paper evaluate --checkpoint <run directory>` and
  `pz_paper tables` ([above](#the-supervised-classifiers-table-6)): the Species score of the evaluation equals
  the test Macro-F1 the training run printed. The same preset under a two-process `torchrun`: refused at 128
  images a step before the dataset was prepared, and, given 32 images per process, trained for two optimizer
  steps of the head with the `Trainer` reporting a total train batch size of 64.

**Run on the arrays the authors stored.**

- Table 2: all 84 cells equal the paper's at three decimals (`pz_paper cached`; mean absolute difference
  0.00024, largest 0.00049; 133 s on three threads).
- Figure 4: the picture is the published one, with its nine phyla, 21 orders and seven *Chaetoceros* species
  in the published order (`pz_paper figure4 --features`). The embedding took four to five minutes with openTSNE
  on two threads, in three runs that gave the same 198,490 positions bit for bit. Two more runs with the same
  seed gave other positions for the same islands: on four threads, 96% of the points more than a unit away; on
  two threads with OpenBLAS's kernels for another type of processor, 64%.

**Not run.**

- Any training on a GPU: none of the six models was trained here, so no number of Tables 2, 3 and 7 was
  recomputed from a model trained with these presets.
- The evaluation of the released CLIP models and of the two baselines on the whole materialised splits: it
  needs a GPU. Tables 3 and 7 have therefore not been recomputed at all: no stored array covers the hold-out.
- `pz_paper materialize` and `pz_paper export-clip` over the whole dataset: five of the 75 shards that hold
  images of the splits were copied, 304,001 of the 3,748,889 images.
- The build of the composite from its sources: about 100 GB of archives and the metadata of each source.
- SLURM itself, a multi-process training step on GPUs or of a CLIP run, the loading of the four starting
  weights, an upload to the Hub.
