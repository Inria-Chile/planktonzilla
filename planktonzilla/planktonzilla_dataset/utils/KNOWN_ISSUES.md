# Known Issues — dataset generation (`planktonzilla/planktonzilla_dataset`)

These are **deliberately deferred, behavior-changing** improvements identified during the
v1.0 tech-debt cleanup. They are **not implemented**, because applying them could change
what the generation scripts produce, and the planktonzilla datasets/models are already
published and **frozen** on HuggingFace Hub ([project-oceania](https://huggingface.co/project-oceania)).

The v1.0 cleanup was strictly **output-preserving**: it added observability (a `logger.warning`
before each silent fallback — see Phase 4) without changing control flow, caught exception
types, return values, or which records get populated. Everything below goes one step further
and *would* alter behavior, so it is recorded here instead.

**How to apply these later (v2 / `HARDEN-01`, `HARDEN-02`):** implement each behind a flag that
**defaults to today's behavior**, and accept it only after a **golden-output diff against the
published HuggingFace reference**. Never regenerate or re-publish the frozen artifacts from a
changed code path without that diff.

> **Two caveats on that gate, both true as of 2026-08-04 and still true on 2026-12-12 — read
> before relying on it.**
>
> 1. **The golden-diff harness does not exist.** No test in `tests/` compares a build against
>    the published `project-oceania/planktonzilla-17M`. The `test_taxonomy_known_issues.py` /
>    `test_taxonomy_lookup_equivalence.py` suites *pin* today's values so a change goes red —
>    valuable, but that is not the same as diffing against the published reference. Every
>    `→ HARDEN-01` below is therefore an IOU against a gate nobody has built yet. **Building it
>    is the prerequisite for closing any HIGH-risk item**, not a step inside closing one.
> 2. **`HARDEN-01` / `HARDEN-02` are defined in `.planning/REQUIREMENTS.md`, which is
>    gitignored** (`.gitignore:248`) and therefore absent from a fresh clone. The identifiers
>    are stable enough to cite, but a reader outside the maintainer's working tree cannot
>    resolve them. Treat the risk labels and exit conditions **in this file** as the
>    authoritative statement of what each deferral means.

**Observability note:** every site below already emits a `logger.warning`/`logger.debug` as of
Phase 4, so these failures are no longer silent — only their *handling* is unchanged.

**The taxonomy table is a different case since 2026-12-12.** The deferrals above concern code,
and the artifacts published on HuggingFace Hub are still frozen; the taxonomy table in the
repository, `planktonzilla_taxonomy.csv`, no longer is. The project team curated it by hand on
2026-12-12 — *the team's manual curation of 2026-12-12*, recorded as **KI-33** — and the data
entries below describe the curated table. Because the golden-diff harness of caveat 1 does not
exist, the curation re-baselined the values the tests pin without a diff against the published
reference. The published dataset keeps the pre-curation taxonomy until a build that took its
taxonomy from the table is pushed to the Hub, and any `pz_planktonzilla` run with a `base` takes it
from the table by default (KI-33).

---

## Index

Entries are numbered in the order they were found, not the order they are read: KI-1..7 and
KI-16..25 are **code behavior**, KI-8..13 are **data** defects in the taxonomy table, KI-31 and
KI-34..37 are **data** questions that the curation of the table on 2026-12-12 left for the
taxonomists, KI-14..15 are **source-license** questions, and KI-26 is a **data** defect in a
source's own sidecar tables; KI-27 through KI-30, KI-32, KI-33, KI-38 and KI-39 are decision logs
like KI-24, and KI-40 and KI-42 are **data** differences between a from-scratch build and the
published dataset.
Numbers are never reused or renumbered — commits, code comments and tests cite them.

**This file lists only what is still open.** Nine resolved entries — KI-11, KI-17..KI-23 and
KI-25 — were moved verbatim to [`RESOLVED_ISSUES.md`](RESOLVED_ISSUES.md) on 2026-08-04, and
four more on 2026-12-12: KI-8, KI-9, KI-10 and KI-13, which the team's manual curation of
2026-12-12 (KI-33) resolved in the table. That file now holds 13 entries: KI-8 to KI-11, KI-13,
KI-17 to KI-23 and KI-25. A number missing from the table below is *resolved*, not withdrawn;
look for it there.

In the risk column, **data-side** means that the issue lies in the values of the taxonomy table: a
correction changes the table at once and nothing that is published, and the published values of the
rows it touches change when the published dataset is next re-synced from the table (KI-33), a
HIGH-risk step that by caveat 1 waits for the golden-output diff unless the maintainers decide
otherwise.

| # | Status | Frozen-output risk | Subject |
| --- | --- | --- | --- |
| KI-1 | open, deferred | HIGH | broad `except Exception` swallows transport failures |
| KI-2 | open, deferred | HIGH | no retry/backoff or socket timeouts on external fetchers |
| KI-3 | open, deferred | HIGH | unbounded Wikidata 429 recursion; loose taxon disambiguation |
| KI-4 | open, deferred | MEDIUM | `--noexp` not threaded into the batch path |
| KI-5 | open, deferred | MEDIUM | a transport-error `None` is cached as a genuine no-match |
| KI-6 | open, deferred | MEDIUM | "API failed" indistinguishable from "no ID" |
| KI-7 | **partly resolved** | MEDIUM | null/separator/engine handling; taxonomy-CSV half is done |
| KI-12 | open, wontfix | HIGH | integer IDs serialized as `"12345.0"` |
| KI-14 | **open, escalate** | downstream-legal | `whoi` recorded as `mit` — 20.5% of the corpus |
| KI-15 | open, bounded | downstream-legal | `planktonset1.0` recorded as `other` — states nothing |
| KI-16 | open, **do not fix** | HIGH | split probe reads the repo root; splits discarded |
| KI-24 | decision log | MEDIUM (rebuild) | `zoolake`/`jedioceans` joined; the licence mix widened |
| KI-26 | open, source-side | none (17M) / republished (frepj) | FREPJ `Sampling date` is free text; 7.1% not a date — normalized, 1.9% null |
| KI-27 | decision log | MEDIUM (rebuild) | `frepj` joined the registry (16th); sidecar inputs became an importer protocol |
| KI-28 | decision log | MEDIUM (rebuild) | `daplankton` joined the registry (17th); Fairdata-resolved, doubly-nested archive, 44 merged classes |
| KI-29 | decision log | MEDIUM (rebuild) | the four Tara Pacific deposits joined (18th–21st, last); the first sources with **no archive** |
| KI-30 | decision log | none (same rows) | `planktonset1.0` is fetched from a mirror we keep; NCEI's on-demand generator cannot resume or be size-checked |
| KI-31 | open, for the taxonomists | data-side | 7 source labels published as two different taxa or buckets across datasets |
| KI-32 | decision log | none | the peri-alpine ZooScan 2024 deposit (issue #13) publishes a table, not images — assessed, not joined |
| KI-33 | decision log | none (17M) / HIGH at re-sync | the team's manual curation of 2026-12-12: 2,006 of the 2,358 rows reviewed by hand and applied |
| KI-34 | open, for the taxonomists | data-side | 352 rows the curation did not review; 85 still carry a label the reviewed rows left |
| KI-35 | open, for the taxonomists | data-side | `ecotaxa_ID` mixes two id spaces and is no longer one value per label |
| KI-36 | open, for the taxonomists | data-side | 49 rows leave a rank blank above a populated one |
| KI-37 | open, for the taxonomists | data-side | open questions in the reviewed rows: two-parent taxa, association labels, look-alikes, … |
| KI-38 | decision log | none (same rows) | Fairdata moved its Download API and asks for a solved proof-of-work challenge; the resolver solves it, and no longer takes a partial package |
| KI-39 | decision log | none (same rows) | a build takes every source's raw files from the Hub backup of the sources, pinned by checksum to one commit; the publishers are the fallback |
| KI-40 | open, documented | none (17M) / MEDIUM on a rebuild of `global_uvp5` | the deposit's UVP5 depths are 1.2 m deeper than the published ones |
| KI-42 | open, documented | schema (a build or a spliced base) | `water_temperature` holds water only; the instrument's readings are in `custom_metadata`; values are kept as recorded and flagged in `validation_issues` |

Two obligations belong to archived entries but are **still open**, and are restated here so
archiving cannot bury them:

| from | open obligation |
| --- | --- |
| KI-21 / KI-24 | `zoolake` and `jedioceans` are verified for reachability and archive shape only; **no full import has completed** |
| KI-23 | deriving the two licence columns is safe; **re-pushing** the published artifact from that schema is still gated |

*KI-17's obligation is **discharged** (2026-08-28): MedPlanktonSet has now had a real run, and
its imagefolder holds exactly **139** class directories, matching the 139 `medplanktonset` rows
in `planktonzilla_taxonomy.csv`. `find_class_root` picked the right level on the archive layout
that could not be verified when the importer was written.*

**The three that want action, in order:** KI-14 (largest open legal exposure), the missing
golden-diff harness (blocks every HIGH item above), and KI-16's discarded split provenance (silent,
and not fixed by the archived KI-25). Two decisions have been pending since 2026-12-12 and are not
ranked with them, because neither is engineering work: whether and when the maintainers re-sync the
published dataset from the curated table (KI-33), a HIGH-risk change that by caveat 1 waits for the
harness unless they decide otherwise and record it in KI-33; and the taxonomists' answers to the
questions that KI-31 and KI-34 to KI-37 put to them.

---

## KI-1 — Narrow the broad `except Exception` clauses to specific types

**Where:** `extract_cox.py` (esearch/efetch), `generate_planktonzilla.py`
(`clean_corrupt_examples_optimized`), `extract_taxon_ids.py` (`search_wikidata_taxon`,
`_extract_property`, `fetch_external_ids`).

**Today:** broad `except Exception` swallows transient network/JSON/IO failures and falls back
to NaN/empty/`None`, conflating "the API failed" with "there is genuinely no data."

**Proposed:** catch only the expected types (e.g. `requests.RequestException`,
`orjson.JSONDecodeError`/`json.JSONDecodeError`, `KeyError`, `IndexError`, `TypeError`,
PIL/decode errors).

**Frozen-output risk: HIGH.** Narrowing lets previously-swallowed errors propagate and abort
runs that previously completed with NaN/empty rows — or, conversely, changes which rows the
corrupt-image filter drops — altering metadata columns and **row counts**. → `HARDEN-01`.

**Since:** the metadata requests are made by each source's importer
(`planktonzilla/dataset_import/metadata.py`), not by the dataset build: a request that fails
raises `MetadataError` and stops the build, and the counts by outcome are saved in
`<output_dir>.metadata_fetch_report.json` beside the dataset. A source carried over from a
`base` keeps what the report beside that base says of it, one carried over from a base without
a report is listed under `carried_over_without_counts`, and a dropped source leaves the file.
A from-scratch build therefore has metadata values the published dataset lacks or holds
differently (among them JEDI timestamps, now UTC and no longer the Japan time of the file names).

## KI-2 — Add retry/backoff + socket timeouts to the external fetchers

**Where:** `extract_cox.py` NCBI Entrez `esearch`/`efetch` (currently no retry, no timeout — a
failed batch is silently dropped or truncated).

**Today:** a transient failure means those sequences/records are simply missing from the output.

**Proposed:** bounded retry with exponential backoff on 429/5xx, plus explicit socket timeouts.

**Frozen-output risk: HIGH.** Retrying can **recover records the original run dropped**, changing
the produced FASTA / `summary.csv` and row counts versus the frozen reference. → `HARDEN-01`.

**Resolved for the build.** Its metadata requests are retried with backoff and time out
(`MetadataContext.request` in `planktonzilla/dataset_import/metadata.py`); see KI-1.

## KI-3 — Bound the Wikidata 429 recursion and tighten taxon disambiguation

**Where:** `extract_taxon_ids.py` `search_wikidata_taxon`.

**Today:** (a) on HTTP 429 it `time.sleep(2)` and **recurses unbounded**; (b) it accepts the
first result whose description loosely contains a biological keyword (substrings like `order`,
`organism`), which can match the wrong entity.

**Proposed:** convert the 429 path to a bounded backoff loop; require exact / word-boundary
keyword matching for disambiguation.

**Frozen-output risk: HIGH.** Tighter disambiguation changes **which Qcodes resolve**, hence the
resolved `aphia_ID` / `NCBI_ID` / `BOLD_ID` values. → `HARDEN-01`.

## KI-4 — Honor `--noexp` and revisit `skip_empty` in `process_csv`

**Where:** `extract_cox.py` `process_csv` / `get_cox_sequences`.

**Today:** `process_csv` calls `get_cox_sequences(..., expand_to_children=True)` hard-coded — the
`--noexp` CLI flag is not threaded into the batch path. The `skip_empty=False` branch also
changes which "no-ID" rows are written to `summary.csv`.

**Proposed:** thread `--noexp` through to the batch path; make the `skip_empty` semantics
explicit and consistent.

**Frozen-output risk: MEDIUM.** The frozen artifacts were produced on the success path
*without* `--noexp` and with default `skip_empty`, so a clean re-run with today's invocation is
often inert — but the change is genuinely behavior-altering for other invocations. → `HARDEN-01`.

## KI-5 — Don't cache a `None` that came from a transport error

**Where:** `extract_taxon_ids.py` `search_wikidata_taxon` + `_SEARCH_CACHE`.

**Today:** a `None` produced by a network/transport failure is cached identically to a genuine
"no match," so a later retry within the same run cannot recover it.

**Proposed:** cache only genuine no-match results; leave transport failures uncached (retryable).

**Frozen-output risk: MEDIUM.** Changes which taxa eventually resolve. → `HARDEN-01`.

## KI-6 — Distinguish "API failed" from "no ID" in `fetch_external_ids`

**Where:** `extract_taxon_ids.py` `fetch_external_ids` batch loop.

**Today:** when a batch ultimately fails, every Qcode in it is filled with `None` IDs —
indistinguishable from Qcodes that legitimately have no external ID.

**Proposed:** add a status indicator (e.g. a column) so downstream consumers can retry only the
true failures.

**Frozen-output risk: MEDIUM.** Adds/changes columns and alters the `None`-fill fallback. →
`HARDEN-01`.

## KI-7 — Reconcile null / separator / pandas-vs-polars CSV handling

**Where:** `extract_taxon_ids.py` (the two output CSVs, empty-string vs `null` asymmetry; polars)
vs `update_planktonzilla.py` (`build_sync_dict`, pandas) and the `";"` vs `","` separators.

**Today:** the two `extract_taxon_ids` output CSVs differ in empty-string vs null representation,
and the suite mixes pandas and polars with different separators, so null/dtype representation is
not uniform.

**Proposed:** unify on one CSV engine + separator convention and a single null representation.

**Frozen-output risk: MEDIUM.** Shifts null/dtype representation in the produced CSVs. →
`HARDEN-01`.

**Partially resolved (taxonomy-CSV half).** The `generate` vs `update` divergence is gone:
both now read `planktonzilla_taxonomy.csv` through the single polars reader
`generate_planktonzilla.build_taxonomy_lookup`, and `update_planktonzilla.build_sync_dict`
is a thin projection of it. The pandas implementation was deleted, so the two paths **cannot**
drift again — there is only one.

This was provably zero-drift: over the shipped CSV the two implementations agree on all 16
synced columns × 1485 rows, in value **and** Python type.
`tests/test_taxonomy_lookup_equivalence.py` pins that against a verbatim copy of the deleted
pandas reader, and keeps pinning it forward — the two would *not* agree on every possible CSV
(a numeric-only `ecotaxa_ID` column with blanks makes polars infer `Int64` → `328` where
pandas infers `float64` → `"328.0"`, exactly the KI-12 shape), so a future CSV edit that
enters that regime turns the test red instead of silently rewriting ID values.

One deliberate behavior change came with it: a duplicate `(Dataset, Raw_Labels)` key used to
hard-raise in the pandas path and be silently last-wins in the polars path. It now **warns and
keeps the last row** — the generation path's long-standing behavior, made visible. The shipped
CSV has no duplicates.

**Still open:** the `extract_taxon_ids.py` output CSVs (empty-string vs `null` asymmetry) and
the `";"` vs `","` separator convention. Those are untouched. → `HARDEN-01`.

## KI-16 — The split probe in the build path reads the repository root, not the imagefolder

**Where:** `generate_planktonzilla.py`, `import_and_redefine_source` — the `split_path = root /
alias` probe.

**Today:** `root` there is the module-level pyrootutils **repository** root, not the source's
`imagefolder_dir`. `DatasetImporter.import_dataset` runs the identical probe correctly rooted at
its own imagefolder, so this is a copy-paste slip. No `train/`, `validation/`, `val/` or `test/`
directory exists at the repository root, so `data_files` is always empty and control always
reaches the single-split fallback. Consequences:

- `n_splits` is always `1`, so `original_path` is always the last **two** path chunks
  (`/<class>/<file>`) rather than three. Pinned by
  `tests/test_gen_planktonzilla_lensless_e2e.py`, now over **both** imagefolder layouts.
- **Split provenance is discarded at build time.** The consolidated dataset records no trace
  of which upstream split an image came from, so a lensless `test/` image is indistinguishable
  from a `train/` one. Anyone splitting planktonzilla-17M for evaluation cannot honour the
  upstream boundary, and may train on images a source reserved for testing. This is silent —
  nothing in the schema signals the information was dropped.
- A stray `train/` directory at the repository root would hijack `data_files` for **every**
  source at once. The repo already contains `tests/`; the trigger name is `test/`, one
  character away.
- ~~The depth-2 fallback glob cannot read the split layouts…~~ — that consequence was real but
  understated, and it is **fixed**. See **KI-25** in [`RESOLVED_ISSUES.md`](RESOLVED_ISSUES.md), a separate defect in the fallback,
  not in this probe.

**Do NOT fix.** `original_path` values are frozen in the published dataset. Carried verbatim
into `import_and_redefine_source` under a `# KNOWN ISSUE:` comment. → gate any correction on a
golden diff (`HARDEN-01`).

**Correction to the original freeze rationale (2026-08-04).** This entry used to argue that a
per-source refresh places rebuilt rows "beside rows carried over from that published dataset,
so the two would disagree **within one artifact**", which reads as one image acquiring two
identities. That cannot happen, and `IDENTITY_COLS` is a misleading name for what these
columns do: nothing joins, dedups or matches on them — the constant is referenced only by its
own definition and by `CONSOLIDATED_COLUMNS`. Splicing is **whole-source**, keyed on the
`dataset` column alone (`make_planktonzilla.py`, `base_indices[name]`), so a rebuilt source
replaces *all* of its rows and a carried source keeps *all* of its rows. `original_path` is
per-source relative provenance, and its only two readers take the last chunk — the filename —
so path depth is inert to them.

The real breakage is one level up, and it still justifies the freeze:

- A from-scratch build would emit the corrected 3-chunk paths, while an incremental run that
  carries a source over from base would emit 2-chunk. That violates the invariant stated in
  `make_planktonzilla.py` — *"an incremental run is row-for-row identical to a from-scratch
  one"* — which `tests/test_make_planktonzilla_splice.py` asserts.
- One artifact would carry one source's paths in a different shape from the other fourteen.

**Frozen-output risk: HIGH.** Changes a published column for every row of any rebuilt source.
→ `HARDEN-01`.

## KI-24 — `zoolake` and `jedioceans` joined the registry; the licence mix widened

**Where:** `configs/generate_planktonzilla.yaml` `datasets`.

**Change (2026-08-01, maintainer decision).** Both were added as active entries once
KI-21 (archived) established that neither needs a hand-downloaded archive. They are **appended, not
inserted**: registry order is the concatenation order of the output, so every existing
source keeps the index it already had.

`sykezooscan2024` followed the same day, once its Fairdata resolver (KI-21) and its
wrong-path `_prepare_imagefolder` (KI-22) — both archived — were fixed and verified end to end. The
registry now covers **all 15** sources of the published dataset, so a from-scratch build
reproduces it rather than 12 of its 15 parts.

**Licence consequence, stated plainly.** `jedioceans` is **CC-BY-SA-4.0** and is the only
ShareAlike source. A rebuild therefore mixes:

| terms | sources |
| --- | ---: |
| `cc-by-4.0` | 7 |
| `cc-by-nc-4.0` | 5 |
| `cc-by-sa-4.0` | 1 |
| `mit` | 1 |
| `other` | 1 |

*Update 2026-12-12:* the table counts `zoolake` under `cc-by-4.0`, as recorded before the
correction below; it is `cc0-1.0`. With the six sources that joined since, all `cc-by-4.0`, the
21 sources of the registry carry `cc-by-4.0` (12), `cc-by-nc-4.0` (5) and `cc-by-sa-4.0`,
`cc0-1.0`, `mit` and `other` (1 each).

ShareAlike and NonCommercial cannot both be satisfied by a single licence on a combined
work, so the aggregate **cannot** be relicensed as one thing — it could not before
either, but this makes it unambiguous. What makes the mix tractable is that every row
carries its own `license` / `license_url`, so a consumer filters rather than relying on a
dataset-level statement. The published dataset already contained all three of these
sources, so this changes what a *rebuild* produces, not what is published.

**The aggregate IS licensed on the Hub**, in
[`LICENSE.md`](https://huggingface.co/datasets/project-oceania/planktonzilla-17M/blob/main/LICENSE.md),
and that document is the authority — not this repository. It structures the corpus in
three layers: each image keeps its source collection's licence with no aggregate
override; the planktonzilla contributions (harmonised taxonomy, derived metadata,
splits, docs, scripts) are CC BY 4.0; and the compilation itself, including any sui
generis database right, is CC0 1.0. It reaches the same conclusion this entry does —
share-alike and non-commercial are mutually incompatible, so per-source licensing is the
only available structure — and it records that images are redistributed byte-identical,
which is what keeps the repository a *Collection* rather than an Adaptation and stops
CC-BY-SA propagating to the other fourteen collections.

**One discrepancy found and fixed (2026-08-01).** Comparing `DATASET_LICENSES` against
that LICENSE.md, fourteen of fifteen agreed; **`zoolake` did not**. It was recorded as
`cc-by-4.0` here (transcribed from its importer config) while the published notice
states **CC0 1.0 — no attribution required**, verified at the originating EAWAG deposit.
The repository value over-stated the restriction. Corrected in
`configs/dataset_import/zoolake.yaml` and `DATASET_LICENSES` together, since the drift
test compares them.

This mattered because `zoolake` had *just* become an active registry entry (above): a
rebuild would otherwise have stamped the wrong, more restrictive licence on every
zoolake row. The LICENSE.md notes that seven sources differ from earlier statements —
including the paper's Table 8 — always in the over-stating direction, so the repository
is the side that lags. **When the two disagree, the published LICENSE.md wins.**

**Frozen-output risk: MEDIUM, rebuild-only.** Nothing published changes; the published dataset
already contained all three sources. But a from-scratch build now emits three sources it did
not before, and the corrected `zoolake` slug changes the `license` value every zoolake row
would be stamped with on a rebuild. Registry order was preserved by appending, so no existing
source's index moved.

**Buildability caveat (2026-08-04).** "The registry now covers all 15 sources … so a
from-scratch build reproduces it" was true of the *registry* and false of the *build path*:
two of the newly active entries could not be built at all. See **KI-25**
(in [`RESOLVED_ISSUES.md`](RESOLVED_ISSUES.md)), now fixed. The claim
holds as of this date, with the caveat that `zoolake` and `jedioceans` have still only been
verified for reachability and archive shape, not by a completed import.

---

## KI-26 — FREPJ `Sampling date` is hand-typed free text; 7.1% of rows are not a date

**Where:** the upstream sidecar tables `Table_S3.csv` (40x) / `Table_S4.csv` (100x), column
`Sampling date` — md5-pinned, fetched by `FREPJDatasetImporter.ensure_sidecars` into the
gitignored `<data_dir>/frepj_tables/` (the crosswalk CLI's `DEFAULT_TABLES_DIR` on a default
run) — consumed by `FREPJMetadata` through `frepj_tables.parse_sampling_date`.

**Found 2026-08-25** while assessing the v1.2 lifecycle. The `project-oceania/planktonzilla-frepj`
published on 2026-07-11 carried the column verbatim as `date` and left the consolidated
`timestamp` null for every FREPJ row. 6,273 of its 88,686 rows (7.07%) held something other
than `YYYY.MM.DD` — `20200917`, `2022.06,10`, `230815inba_funato`, `2021.11.011`, `2020.08.dd`,
`akanko1`, `tsuruoka_100`, … — copied straight from the upstream tables (5,906 rows in
Table_S3, 367 in Table_S4). The VAL-02 gate tested the column for non-null only, so it passed.

**What the build does now (maintainer decision, 2026-08-25).** The date lives in `timestamp`
only, as ISO `YYYY-MM-DD`; no raw copy is kept (the tables are pinned and refetchable), and
the magnification and raw site token moved into the `custom_metadata` JSON object.
`parse_sampling_date` applies fixed rules and **never guesses**:

| family | rows | rule | result |
| --- | ---: | --- | --- |
| `YYYY.MM.DD` (incl. `2019.11.6`) | 82,427 | the intended format | date |
| `YYYYMMDD` | 3,704 | dots omitted | date |
| `YYMMDD<site>` (`230815inba_funato`) | 430 | six-digit 20YY prefix | date |
| `YYYY.MM,DD` | 65 | a comma for the second dot | date |
| embedded run (`biwako_20211122(462)`, `biwa230213_100`) | 94 | first 8- or 6-digit run | date |
| `YYYY.MM.DDD` (`2021.11.011`) | 611 | drop one digit → candidates; kept only if Table_S1 records exactly **one** of them for the site | 259 dated, 352 null |
| month-only (`2020.08.dd`, `2016.11.`, `2311asahiyama_dai`) | 464 | — | null |
| bare site token (`akanko1`, `tsuruoka_100`, `akanko_557,558`) | 891 | — | null |

Net: **86,979 rows (98.1%) dated, 1,707 null.** VAL-02 now fails on any non-ISO `timestamp`
(`Timestamp Shape`) and on coverage below the 98% floor (`Timestamp Coverage`,
`--timestamp-floor`), so a regression in either direction blocks publish.

**Frozen-output risk: none for `planktonzilla-17M`** — FREPJ is in the registry since
2026-08-25 (KI-27) and enters the published artifact only with the v1.2 push. The
intermediate `planktonzilla-frepj` repo was **republished** from this build on 2026-08-25
with the Phase-19 helper (`v1.0.0-frepj` tags the old revision, `v1.2.0-frepj` the new),
which changed its schema: `date` / `magnification` / `site` became `timestamp` +
`custom_metadata`, and the `license` / `license_url` columns it predated were added.

**Upstream.** Worth reporting to the FREPJ authors (the 352 Lake Biwa rows are unrecoverable
without them); not blocking.

---

## KI-27 — `frepj` joined the registry (sixteenth); sidecar inputs became an importer protocol

**Where:** `configs/generate_planktonzilla.yaml` `datasets`; `DatasetImporter.sidecar_targets` /
`missing_sidecars` / `ensure_sidecars`; `RedefineDataset.attach_sidecars`;
`make_planktonzilla.ensure_source_sidecars` and the `sidecars:<source>` pre-flight check.

**Change (2026-08-25, maintainer decision).** `{name: frepj, import_name: frepj, cleanup: false,
redefiner: frepj}` is **appended, not inserted** — registry order is the concatenation order of
the output, so the fifteen published sources keep the index they already had. It is
`cc-by-4.0`, so the licence mix's set of terms is unchanged.

FREPJ is the first source whose *redefine* step needs inputs outside its archive on every
run: three md5-pinned geodata tables (Table_S1/S3/S4, 8.6 MB, figshare article 26891563) and
the committed site crosswalk. Rather than special-case the source name in the pipeline, the
importer base class gained a three-method **sidecar protocol** (declare / check / obtain) and
`make_planktonzilla.py` calls them for every source and knows no source by name. Consequences, stated plainly:

- A from-scratch `pz_planktonzilla` needs no manual step: the FREPJ importer fetches the
  tables into `<data_dir>/frepj_tables` — with its own download config and the project
  User-Agent — **before the first import**; `FREPJMetadata` then joins them offline.
- A reuse run whose imagefolder exists but whose tables are missing is decided in seconds,
  up front, not hours in at the sixteenth source; `check_downloads=needed` probes the tables
  and counts such a source as one the run fetches. `dry_run=true` reports `sidecars:frepj`.
- A verified table is never re-fetched, `refresh=redownload` included — delete the file to
  force one. A committed file that is gone is a blocking failure (no run can repair a checkout).
- `pz_generate_planktonzilla --config-name generate_frepj_only` (the standalone republish path)
  goes through the same seam and behaves identically.

**Frozen-output risk: MEDIUM, rebuild-only.** Nothing published changes; a from-scratch build now
emits a sixteenth source. (It was appended last when this was recorded; `daplankton` was appended
after it — see KI-28 — which left its index unchanged.) The fifteen existing sources' rows are byte-identical
(`sidecar_targets() == []`, `ensure_sidecars() == {}` — pinned by
`tests/test_dataset_import_configs.py::test_sources_without_sidecars_are_unchanged`).

**Known imprecision (accepted).** On a `check_downloads=needed` run with the imagefolder built and
only the tables missing, `download:frepj` probes all five targets, archive included, so a dead
archive host blocks a run that would not have fetched it, and the 963 MB inflates the free-space
estimate (a non-blocking WARN at worst). `global_uvp5` has the same shape on `refresh=rebuild`.

**Three more consequences, accepted and stated here (review of 2026-08-25):**

- An explicit `sources=[…the fifteen…]` list is now a *strict subset* of the registry, so the
  partial-overwrite guard applies to it: over an existing `output_dir` with `base=null` it is
  refused unless `allow_partial_overwrite=true`. `sources=all` (the default) is unaffected.
- The deprecated `pz_generate_planktonzilla` obtains a source's sidecars at that source's turn
  (through the shared seam), not up front — for the sixteenth entry, hours in on a full build.
  `pz_planktonzilla` is where fail-in-seconds lives; the deprecated command is left as is.
- `pz_planktonzilla` verifies the sidecars twice per source — up front in `ensure_source_sidecars`
  and again in the seam, which also serves the deprecated command. Both calls are idempotent
  (a streamed md5 per table, no download when the pin holds), so the second costs milliseconds.

---

## KI-28 — `daplankton` joined the registry (seventeenth); a doubly-nested archive and a five-root class merge

**Where:** `configs/generate_planktonzilla.yaml` `datasets`; `configs/dataset_import/daplankton.yaml`;
`dataset_import.daplankton_layout` / `daplankton_importer`;
`dataset_import.dataset_importer.FairdataPackagedDatasetImporter`; the 44 `daplankton` rows appended
to `planktonzilla_taxonomy.csv`.

**Change (2026-08-27, maintainer decision).** `{name: daplankton, import_name: daplankton,
cleanup: false, redefiner: none}` is **appended, not inserted** — registry order is the
concatenation order of the output, so the sixteen entries above keep the index they already had.
It is `cc-by-4.0`, so the licence mix's set of terms is unchanged; the slug was read from three
independent places (the Metax record's `access_rights.license`, the Etsin landing page, and the
`readme.md` bundled inside the archive).

DAPlankton is the second Fairdata-published source, so the Download API flow that had lived inside
`SYKEZooScan2024DatasetImporter` — request a package, poll, authorize a **single-use** URL, fetch it
exactly once — was extracted unchanged into `FairdataPackagedDatasetImporter` and is now shared.
Copying it was the alternative; its whole reason for existing is a failure mode (a second GET on a
consumed token returns 401) that is invisible until it happens.

Two properties of the source drive the importer, both established by downloading the real
2,739,982,748-byte package on 2026-08-27, matching its declared sha256, and enumerating all 112,040
entries:

- **The archive is doubly nested.** The package holds exactly one member,
  `DAPlankton/DAPlankton.zip`, which is itself the real archive, so a single unwrap yields a zip
  rather than class folders. The importer unwraps twice and *locates* the subset roots
  (`find_archive_root`) instead of hard-coding a path. Consequence: a from-scratch import wants
  roughly **9 GB** free under `data_dir` (package + unwrapped archive + merged imagefolder), and
  `cleanup: false` keeps the first two.
- **The label space is five-fold redundant.** Images are laid out
  `<subset>/<instrument>/<class>/` over two subsets (`DAPlankton_lab`, 15 cultured classes;
  `DAPlankton_sea`, 31 Baltic field classes) and three instruments (IFCB, CytoSense, FlowCam —
  which imaged the cultures only, hence five roots, not six). Subset and instrument are per-image
  provenance, not five label spaces, so the five roots are merged into **one class dir per taxon**,
  the policy KI-27's FREPJ-Z already applies to its two magnifications. That is 46 class slots but
  **44 distinct taxa**: `Aphanizomenon_flosaquae` and `Pseudopedinella_sp` are imaged in both
  subsets. Provenance survives as a filename prefix (`lab_cs_`, `sea_ifcb_`, …) readable in
  `original_path`, and the prefix is load-bearing — per-folder counters restart, so basenames
  collide five ways without it.

**Taxonomy.** 44 rows appended at EOF, after the frepj block, leaving the first 1,486 lines,
sha256-frozen at the time, untouched. 31 reuse `syke_ifcb_2022` rows verbatim (DAPlankton_SEA
follows that dataset's label scheme and its 31 classes are a strict subset of those 50); 4 more
reuse an existing row; 9 were resolved against WoRMS, NCBI, Wikidata and BOLD, with anything an
authority could not confirm left **blank rather than guessed**. Reuse is not tidiness:
`test_forward_id_mapping_is_clean` fails if one `proposed_label` carries two different values in an
ID column, so an independent re-lookup differing by a digit would break the suite.

*Update 2026-12-12.* The team's manual curation of 2026-12-12 (KI-33) changed 37 of these 44 rows
and 1,249 of the 1,485 base rows, so the first 1,486 lines are no longer the bytes they were;
`tests/test_frepj_taxonomy_coverage.py::test_base_rows_are_pinned_byte_for_byte` pins the curated
base now. Counted as `tests/test_daplankton_taxonomy_coverage.py` counts them, 33 rows reuse a row
of another source (32 verbatim, one pinned exception) and 11 carry a label and ids of their own.
`test_forward_id_mapping_is_clean` now covers the four authority id columns only, since
`ecotaxa_ID` stopped being one value per label (KI-35).

**Frozen-output risk: MEDIUM, rebuild-only.** Nothing published changes — `daplankton` is absent
from `samples.json` and listed in `_RECORDED_BUT_NOT_YET_PUBLISHED` alongside `frepj` — but a
from-scratch build now emits a seventeenth source (appended last when this was recorded; the four
Tara Pacific sources of KI-29 now follow it).

**Known imprecision (accepted).** The importer's completeness check counts the images *present in
the imagefolder* against `N_IMAGES` and warns on a mismatch. It is a diagnostic only: nothing
raises, and the taxonomy join does not read the count. A deliberately partial or manually staged
import will therefore emit one WARNING per run.

---

## KI-29 — the four Tara Pacific deposits joined the registry (18th–21st, last); the first sources with **no archive**

**Where:** `configs/generate_planktonzilla.yaml` `datasets`; `configs/dataset_import/tara_pacific_*.yaml`;
`planktonzilla/dataset_import/{tara_pacific_layout,ecotaxa_client,tara_pacific_importer}.py`;
`metadata_sources.live.TaraPacificMetadata`; the 600 `tara_pacific_*` rows of the taxonomy CSV.

**Change (2026-08-26, answering issue #10).** The four SEANOE deposits of Mériguet et al. 2025
(`essd-17-2761-2025`) are **appended, not inserted**, after `frepj` — registry order is the
concatenation order of the output. All four are `cc-by-4.0`, so the licence mix's set of terms is
unchanged. Together they add ~2.35 M objects, `tara_pacific_decknet` alone ~1.58 M.

They are the first sources with **nothing to download**. Each deposit publishes an EcoTaxa **TSV
export** — per-object metadata and morphological features, no vignettes (verified by opening every
archive) — and names the public EcoTaxa projects that hold the images. EcoTaxa's archive export
needs an account (`POST /api/object_set/export` → `403 Not authenticated`), so the importer walks
the public read API: a per-object manifest, then one vignette per object from `/vault`. The
manifests are declared through the KI-27 **sidecar protocol**, so the pipeline needed no new seam.

Consequences, stated plainly:

- `download_uris` is empty for all four and `_download_and_extract` is a no-op that says so. There
  is no `.zip` to hand-download if EcoTaxa is unreachable; `dry_run=true` reports `sidecars:` and
  `check_downloads` probes the seven project endpoints.
- The metadata step reads the same manifests, with one EcoTaxa request per net sample and one
  environmental table; it asks nothing per image (2.35 million objects).
- Class folders are named from the committed `tara_pacific_classes.tsv` map keyed by the EcoTaxa
  taxon id, **not** by the live display name: EcoTaxa renames taxa in place (the 2024 exports and
  the live API already disagree on 12+ labels per source for the same taxa), and a renamed folder
  would silently repoint every `Raw_Labels` join key. A rename is reported; a taxon new to EcoTaxa
  is skipped, because it has no taxonomy row.
- The vignette fetch is resumable and refuses to finish while more than
  `ecotaxa_max_missing_images` (default 0) are missing.

**Upstream defect, recorded not worked around.** The DeckNet deposit's `100% > 501 pixels` archive
(`.../00915/102697/data/114288.zip`) serves its full advertised 281,669,134 bytes and is still
unreadable: its end-of-central-directory offset overshoots the file by exactly 4,000,000 bytes
(`unzip`: "missing 4000000 bytes in zipfile"), and the entries straddling the gap cannot be read.
Confirmed on two independent downloads, 2026-08-26. Nothing here reads it.

**Inherited data issue, propagated knowingly.** Three of the 600 taxonomy rows take a lineage that
contradicts EcoTaxa's tree, because rules 1–2 of the curation engine reuse the lineage the master
CSV already records for a `proposed_label` (the table's own one-label-one-lineage invariant).
`Odontella sp.` is a repair — EcoTaxa hangs it under the *springtail* genus. `Ctenophora<Animalia`
and `part<Ctenophora` are **not**: the CSV has mapped `ctenophora` to the DIATOM genus (aphia
163921) since long before this milestone, across nine rows of six zooplankton-imager sources where
the comb jelly is the only plausible reading. These two rows follow the table rather than mint a
second `ctenophora` lineage; correcting the homonym is a separate change to all eleven rows, gated
on a golden-output diff like every other data item here. All three are enumerated in
[`TARA_PACIFIC_TAXONOMY_RECONCILIATION.md`](TARA_PACIFIC_TAXONOMY_RECONCILIATION.md) and asserted
to be the *only* three by `tests/test_tara_pacific_taxonomy.py`.

*Update 2026-12-12.* The team's manual curation (KI-33) settled the homonym table-wide. The 12
rows that carried `ctenophora` — the nine above and three Tara Pacific rows, `part<Ctenophora` of
the HSN and Manta deposits and `Ctenophora<Animalia` of the Manta deposit — are now the comb
jellies (animalia > ctenophora, aphia 1248); two `planktonset1.0` cydippid rows joined them, and
no row carries aphia 163921 any more. `Odontella sp.` is now `odontella_sp.`, with no lineage
(KI-37). The test that asserted the *only* three was retired;
`test_the_curated_block_differs_from_the_ecotaxa_lineage_exactly_as_pinned` replaces it.
`build_tara_pacific_taxonomy.py`, whose rules this entry describes, is now kept as the record of how
the block was drafted and is not run on the table again (KI-33).

**Frozen-output risk: MEDIUM, rebuild-only.** Nothing published changes; a from-scratch build now
emits twenty-one sources, the four last (twenty when this was recorded, before `daplankton`, KI-28,
was placed ahead of them). When this was recorded the first 1,715 lines of the taxonomy CSV were
still byte-frozen, and the fifteen archive-only sources still declare no sidecars.
*Update 2026-12-12:* the first 1,715 lines are no longer byte-identical: the curation changed 1,438
of the 1,714 rows they hold, and 478 of the 600 Tara Pacific rows. The table in the repository is no
longer frozen; the artifacts published on HuggingFace Hub still are, and keep the pre-curation
taxonomy until a build that takes its taxonomy from the curated table is pushed (KI-33).

---

*Recorded 2026-06-17 during the v1.0 dataset-generation cleanup (Phase 7, `KNOWN-01`).
`HARDEN-01` / `HARDEN-02` are defined in `.planning/REQUIREMENTS.md`, which is **gitignored**
and absent from a clone — see the caveat at the top of this file.
KI-16 through KI-24 recorded 2026-08-01 during the `pz_planktonzilla` consolidation.
KI-25, and the corrections dated 2026-08-04 throughout, from a full re-audit of every entry
against the code as it stands — the same pass that archived the nine resolved entries to
[`RESOLVED_ISSUES.md`](RESOLVED_ISSUES.md). KI-26 and KI-27 recorded 2026-08-25 during the v1.2
(FREPJ) lifecycle assessment and the registry join that followed it. KI-28 recorded 2026-08-27
with the daplankton registry join (issue #17). KI-29 recorded 2026-08-26 with the Tara Pacific
registry join (issue #10).*

---

## KI-30 — `planktonset1.0` is fetched from a mirror we keep, not from NCEI's on-demand generator

**Where:** `configs/dataset_import/planktonset1.yaml` (`archive_mirrors`, `download_uris`);
`PlanktonSet1DatasetImporter`, `DatasetImporter._fetch_archive_verified` and `_fetch_from_mirrors`
in `planktonzilla/dataset_import/dataset_importer.py`; `scripts/mirror_planktonset1.py`. Output rows
are **unchanged** — same 60,736 images.

**Change (2026-08-28).** `download_uris` never named a stored file. It names NCEI's Archive
Management System *download* endpoint, which tars accession 0127422 **on demand**. Measured against
the live service 2026-08-27: ~22 s to first byte, then ~0.6 MB/s (≈1 h for the archive), `Range`
**ignored** (a ranged GET answers `200`, not `206`), `Transfer-Encoding: chunked` with **no
`Content-Length`**, and a sustained `503` that was still returning `503` a full day later.

So every run was an hour-long transfer that could not resume and could not be size-checked, and any
interruption lost all of it. Two things hid this: `datasets` 5.0.1 declares but never reads
`resume_download` or the `DownloadConfig` `max_retries` the project was passing (so the promised
resume and five retries did not exist), and `datasets` + fsspec probe HEAD-then-GET, making the
server build the tarball two or three times per attempt.

Three consequences, recorded because they change how this source behaves:

- The archive is fetched by `_fetch_archive_verified`, not `DownloadManager`: one request per
  attempt, real retries, and a **gzip-framing check fed from the chunks as they arrive** — the only
  truncation signal available when the server discloses no size.
- The class tree is **located** (`FINAL_Plankton_Segments*`, then `find_class_root`) instead of
  walked to via `0127422/2.3/data/0-data/FINAL_Plankton_Segments_12082014`. That path pinned the
  accession **version**, and upstream already publishes 1.1, 2.2 and 2.3; `Path.glob` on a missing
  path yields nothing rather than raising, so a 2.4 re-release would have silently produced an empty
  imagefolder — the KI-22 / WHOI failure mode, latent here.
- The data is **121 classes / 60,736 JPEGs / 108,723,866 bytes and immutable since 2015**, so it is
  now mirrored once (`scripts/mirror_planktonset1.py`, over FTP) and imported from that archive via
  `manual_download_local_file_names`. NCEI's uptime leaves the critical path entirely.

FTP, not the HTTPS form of the same mirror: `ncei.noaa.gov/robots.txt` says `Disallow: /data*`,
which covers the HTTPS mirror path, while the FTP tree is the bulk route the accession landing page
itself advertises. Mirroring is ~4.3 h at 4 workers (~4 files/s) and resumable; it is slower than
the archive whenever the archive is up, which is why the generator stays the default route.

*Verified 2026-08-28 end to end: mirrored 60,736 files / 108,723,866 bytes with 0 failures, packaged
to a 91,292,764-byte `.tar.gz`, imported through `pz_import_dataset action=import`, and the built
imagefolder holds 121 classes / 60,736 images / 108,723,866 bytes whose names match the 121
`planktonset1.0` rows of the taxonomy CSV exactly, in both directions. Unrelated to
[KI-15](#ki-15--planktonset10-is-recorded-as-other-which-states-nothing), which concerns this same
source's `license: other`.*

**Update (2026-12-13) — the mirror is now the first automatic route, not a manual one.** The change
above left the generator as `download_uris` and the mirrored archive as a file each machine had to
build or carry by hand, so a fresh machine still depended on NCEI. On 2026-12-13 it did not answer:
a pre-flight on a fresh machine hit a `ReadTimeout` on the generator, and NCEI's own landing page and
ISO metadata returned `502 Proxy Error`. Three changes take NCEI off the critical path:

- **A pinned copy on the Hugging Face Hub, tried first.** `archive_mirrors` (a new importer field)
  lists copies we keep, each pinned by URL, sha256 and size. `PlanktonSet1DatasetImporter` downloads
  the first one that serves exactly the pinned bytes, and only then falls back to the generator; a
  hand-downloaded archive still shadows both. The URL names a commit, so it cannot move. The bytes
  are checked on the way in and before a copy on disk is reused, and a mismatch is not retried: the
  server answered in full with another file. The copy lands under `raw_dir/mirror/<sha256 prefix>/`,
  because `datasets` keys its extraction cache on the archive's path alone and would otherwise
  extract a new pin from the old archive's leftovers. The pre-flight judges the routes the same way:
  NCEI's outage is a warning while the mirror serves the archive, and the source is blocked only
  when every route is.
- **The class tree is checked on every route, before anything is copied:** 121 classes, 60,736
  files, 108,723,866 bytes, and the tree digest (`EXPECTED_TREE_SHA256`), the sha256 of the sorted
  `"<sha256 of image>  <class>/<image>"` lines. The digest catches what the counts cannot, such as an
  image moved to another class. The check runs before the copy because a copied imagefolder is
  reused by later runs unchecked, so a short tree that reached it would stay short.
- **`scripts/mirror_planktonset1.py` makes the copy** and no longer needs FTP to repackage a tree it
  already has (`--package-only`). It packages deterministically (sorted entries, one mtime, no owner
  names, no gzip timestamp), which also keeps the mirroring machine's user name and clock out of a
  public file. It prints the size, sha256 and tree digest to pin. It also refuses listing names that
  would write outside the destination (CODE_REVIEW.md #15).

**Where the copy lives (also 2026-12-13): in the backup of every source.** The copy is not a repository
of its own. `pz_backup_sources` (`configs/backup_sources.yaml`) copies the files of all 21 registry
sources, unmodified, into one public dataset repo, `mofomo/raw-plankton-datasets`, one folder per
source, with a card that states each source's provenance, license and citation. Pointed at the
archive above (an `extra_overrides` entry for `planktonset1.0`, as for any hand-downloaded archive),
it uploads it as `planktonset1.0/0127422.2.3.tar.gz` and prints the `archive_mirrors` entry to pin.
The card's note for this source says what the table cannot: NCEI builds its archive on request, so
this file is the FTP-built one, the same images in the same folders, not a byte-identical NCEI
download.

Hugging Face rather than Zenodo or a GitHub release: the project already publishes there, downloads
need no account, and a commit-pinned URL cannot change what it serves. Unlike a Zenodo DOI it can
disappear: squashing the repository's history or deleting it breaks the pin, and the import then
falls back to NCEI. So leave that repository's history alone. The copy must be **public and
ungated**, because the importer downloads it anonymously; `pz_backup_sources` creates the repo
public and reports a private or gated one. The per-source datasets in `project-oceania` are gated,
while `planktonzilla-17M`, which already carries these 60,736 images, is not.

**Update (2026-12-20) — the Hub backup is the first route, through `raw_files_from`, ahead of
`archive_mirrors` and of NCEI.** `mofomo/raw-plankton-datasets` is now **gated**, and every source's
importer reads its raw files there first (KI-39). For this source the archive is looked for in three
places, in this order: the backup's pinned copy, then `archive_mirrors`, then the NCEI generator.
`raw_files_from=origin` leaves out the first, `raw_files_from=backup_only` the other two, and a
hand-downloaded archive still shadows all three. The backup copy is extracted and held to the same
class-tree check as an archive from any other route.

This replaces two statements of the 2026-12-13 text above:

- **An `archive_mirrors` entry cannot point at the backup.** A mirror is downloaded anonymously, with
  no token, and a gated repo refuses that request. The backup is read with the account's token
  instead, which is what `raw_files_from` does. `archive_mirrors` is therefore empty in
  `configs/dataset_import/planktonset1.yaml`, `pz_backup_sources` no longer prints an entry to pin,
  and the field stays for a copy kept at a public, ungated address.
- **The file the pins name is not the FTP-built archive.** `planktonset1.0/0127422.2.3.tar.gz` is
  pinned at 536,666,648 bytes with the NCEI generator's URL as its origin: an archive the generator
  once built, not the 91,292,764-byte one `scripts/mirror_planktonset1.py` packages. Because the
  generator builds its archive on request, two steps that other sources take are skipped here: no
  earlier NCEI download is looked for on disk, and what NCEI serves in a fallback is not compared
  with the pin.

One consequence, stated plainly: with no public mirror configured, a machine **without** access to
the backup is refused there and goes to NCEI's generator, so for that machine NCEI is on the critical
path again. Its remedies are access to the backup, a public copy pinned in `archive_mirrors`, or the
hand-built FTP archive.

---

## KI-32 — the peri-alpine ZooScan 2024 deposit (issue #13) publishes a table, not images

**Where:** nowhere in the code — that is the entry. No config in `configs/dataset_import/`, no entry
in `configs/generate_planktonzilla.yaml` `datasets`, no rows in `planktonzilla_taxonomy.csv`, no
slug in `constants.DATASET_LICENSES`. The record is
[`docs/PERIALPINE_ZOOSCAN_2024.md`](../../../docs/PERIALPINE_ZOOSCAN_2024.md), pinned by
`tests/test_perialpine_zooscan_record.py`.

**Decision (2026-09-18, answering issue #13).** The deposit
([10.57745/9ZD7JW](https://doi.org/10.57745/9ZD7JW), Recherche Data Gouv, CARRTEL/OLA, V1 published
2025-12-11) holds **one file**: a two-sheet workbook of 11,079 ZooScan objects from Lakes Annecy,
Bourget and Geneva across four 2024 seasons — `object_id`, date, lake, EcoTaxa label and lineage,
and ZooProcess morphometry at 10.6 µm/px — plus a three-row station table. It holds **no vignettes**,
and unlike the four Tara Pacific deposits of KI-29 — which have no archive either, but *name* the
public EcoTaxa projects their images live in — it names only the EcoTaxa service. So it is recorded
and not joined: a registry source that cannot produce an imagefolder would fail every build that
selected it.

Five checks stand behind "no images", all run 2026-09-18 and all reproducible without an account:
the deposit lists exactly one file; the `.xlsx` zip has no `xl/media/` member; the CARRTEL Dataverse
holds no companion image deposit; DataCite records no related publication and Crossref no data
paper; and EcoTaxa's anonymous `GET /api/projects/search` returns `instrument` alone — no project id
— which is equally true of the seven Tara Pacific projects this repository already imports from.
`POST /api/object_set/{project_id}/query` stays public once an id is known (re-verified against
project 11292), so the gap is **one identifier**, not an access wall.

**Exit condition.** Someone names the EcoTaxa project id(s) — the depositors, a data paper, or any
account that can see the project. Then this is an ordinary KI-29-shaped source: walk the manifest
with `ecotaxa_client`, restrict to these 11,079 objects by `obj.orig_id`, name class dirs from a
committed taxon-id map rather than the live display name, and carry the table as a sidecar for the
size measurements. Two things to settle first, both in §5 of the record: `etalab-2.0` would be the
**sixth** set of terms in the licence mix (a new slug in `_LICENSE_DEEDS` and `DATASET_LICENSES`,
and a `LICENSE.md` entry), and the taxonomy work is 19 lineages, not 20 labels — `nauplii_Copepoda`
and `nauplii<Copepoda` are one taxon, and three species names differ from the GBIF backbone's.

**Frozen-output risk: none.** Nothing is imported, nothing is published, no row changes. The cost of
this entry is that a future reader does not re-run the five checks to learn the same thing.

---

*Recorded 2026-09-18 with the issue #13 assessment. Kept here rather than in the README's source
table because the table lists sources that build; this one states, with its evidence, why a deposit
does not.*

---

## Data inconsistencies in `planktonzilla_taxonomy.csv` (KI-12, KI-31, KI-33 – KI-37)

KI-1..KI-7, KI-16 and KI-24 above concern **code behavior**. The entries below concern **data**
in `planktonzilla_taxonomy.csv` itself. The first data entries, KI-8..KI-13, of which only KI-12
is still here, were found by a two-method audit on **2026-07-13** (deterministic checks + a
27-agent adversarially-verified multi-lens audit; every finding survived independent
re-verification, and candidate findings explained by a legitimate convention were discarded —
see *Verified non-issues*). The CSV was **not edited** then: the datasets and models derived from
it were published and frozen on HuggingFace Hub — which they still are, while the table in the
repository no longer is — so its defects were recorded here and **pinned** by
`tests/test_taxonomy_known_issues.py` rather than corrected.

The team's manual curation of 2026-12-12 (KI-33) corrected the table itself. It resolved KI-8,
KI-9, KI-10 and KI-13, whose entries moved to [`RESOLVED_ISSUES.md`](RESOLVED_ISSUES.md); it left
KI-12 and KI-31 open; and it opened KI-34 to KI-37 on what it did not review or left undecided.
The test of a resolved entry now guards against its return. The test of an open entry pins the
table as it stands, so that a correction turns it red and is recorded here in the same change.
Row numbers are **0-based data rows** (CSV line = row + 2).

## KI-12 — Integer IDs serialized as floats

**Where:** `aphia_ID` (1,959/1,959), `NCBI_ID` (1,730/1,730), `BOLD_ID` (625/625) — *every*
non-empty cell of the 2,358 rows. When this was recorded on 2026-07-13 the counts were 1293, 1263
and 1262.

**Today:** numeric identifiers are stored as `"12345.0"` (a pandas `int→float` coercion in
NaN-bearing columns), not `"12345"`. `wikidata_ID` is clean (`Qxxxx`); `ecotaxa_ID` is clean
integers / `;`-joined lists (what those integers identify is KI-35). Extends **KI-7**
(pandas-vs-polars null/dtype handling).

**Kept on purpose (2026-12-12).** The team's manual curation (KI-33) did not change the form.
`pz_apply_curation`, the tool that applied it, writes every numeric identifier as `X.0`, so the
rows it did not change kept their bytes and the diff of the table shows the team's changes and
nothing else. Pinned by `test_ki12_float_serialized_ids` and by
`tests/test_apply_taxonomy_curation.py::test_the_shipped_table_is_in_the_serialisation_the_tool_writes`.

**Frozen-output risk: HIGH (systematic).** Re-serializing as ints rewrites every ID cell's
string form in the published CSV. Document only; if fixed, gate on a golden diff. → `HARDEN-01`.

---

## KI-31 — One source label, two different taxa: `Raw_Labels` disagreements across datasets

**Where:** 7 of the 1,622 distinct `Raw_Labels` values (case and whitespace ignored), touching 17
rows. Enumerated with their adjudication in
[`LABEL_CONSISTENCY_WAIVERS.json`](LABEL_CONSISTENCY_WAIVERS.json); reported by
`utils/verify_label_consistency.py` (console script `pz_verify_labels`) and gated by
`tests/test_taxonomy_label_consistency.py`.

**Today:** `Raw_Labels` is the key `build_taxonomy_lookup` joins on, so two rows sharing one are
describing the same imagefolder class directory in two different source datasets. For 7 labels
they publish different taxa, or different buckets. The check sorts a disagreement into one of
three kinds. A `lineage_contradiction` (ERROR) names different taxa at a rank both lineages
populate. A `rank_inflation` (ERROR) extends one lineage past the other with nothing
contradicting, so the label is published finer than it supports. A `label_disagreement` (WARN)
has neither — the deepest populated rank is the same on both sides, or absent on both — but the
label differs. Today there are 3 of the second kind, 4 of the third and no contradiction:

- **3 `rank_inflation`.** `actinula`, a hydrozoan larval stage, is the class `hydrozoa` in
  `global_uvp5` (row 790) and the species `solmundella bitentaculata` in `zooscan` (row 1279);
  the team reviewed both rows, gave both the qualifier `larvae` and kept each taxon.
  `aulatractus` is the label `aulatractus`, with no rank and no identifier, in `global_uvp5` (row
  147) and the family `aulosphaeridae` in `uvp6net` (row 150); both rows were reviewed. `unknown`
  is a non-living bucket with no rank in `zoolake` (row 1471) and the class `thecofilosea` in
  `global_uvp5` (row 1339), a living row the team did not review (KI-34).
- **4 `label_disagreement`.** `crumple sphere` is the living bucket `other_living` in
  `flowcamnet` (row 1231, reviewed) and the artefact bucket `shape` in `planktoscope`,
  `tara_pacific_bongo` and `tara_pacific_decknet` (rows 1244, 1879 and 2012, not reviewed).
  `darkrods` is `other` in `global_uvp5` (row 1015) and `shape` in `flowcamnet` (row 1232), and
  `fiber_detritus` is `detritus` in `planktoscope` (row 542) and `fiber` in `zoocamnet` (row
  705); those four rows are non-living, with no rank. `megalopa`, a larval stage of crabs, is
  `brachyura` in `zoocamnet` and `zooscan` (rows 521 and 523) and `decapoda` in `global_uvp5`
  (row 514). All three were reviewed and are `juvenile`, and their lineages are identical down to
  the order `decapoda`: Brachyura is an infraorder, and the table has no column for it.

**Older findings and new ones.** `actinula`, `unknown`, `darkrods` and `fiber_detritus` stood
before the team's manual curation of 2026-12-12 (KI-33); the rows of the last three were not in
its sheet. `aulatractus`, `crumple sphere` and `megalopa` are new with it: before it, each of the
three folders was published the same way in every dataset (`aulosphaeridae`, `shape` and
`decapoda`), and the curation relabelled some of its rows and not the others.

**How they are adjudicated, and what is asked.** Two are recorded as rank-inflation defects
(`actinula`, `unknown`), as they were adjudicated on 2026-09-01; three as needing taxonomic
adjudication because the committed evidence does not settle them (`aulatractus`, `crumple sphere`,
`megalopa`); and two as bucket naming, which is not a defect (`darkrods`, `fiber_detritus`): no
image under them is given a taxon it does not have, and nothing is asked about them. The waivers
carry the evidence; the questions for the taxonomists are these:

- `actinula`: the team kept the species on the `zooscan` row (1279). Are all of its images
  *Solmundella bitentaculata*? If they are, the two datasets legitimately differ and the finding is
  re-categorised; if not, the row comes down to the class `hydrozoa`, like the `global_uvp5` row
  (790).
- `aulatractus`: is the folder the genus, which then needs a lineage and identifiers on both rows
  (147 and 150), or the family `aulosphaeridae`, as both rows were before the curation?
- `crumple sphere`: is it living plankton, as the `flowcamnet` row (1231) is now, or the artefact
  bucket `shape`, as the three rows outside the sheet still are (1244, 1879 and 2012)?
- `megalopa`: is the `global_uvp5` row (514) `brachyura` too, or at the order `decapoda` on purpose?
- `unknown`: what should the living `global_uvp5` row (1339) publish? It is the class `thecofilosea`
  under a folder name that says nobody knew, and the team did not review it (KI-34).

**History.** The check was added on 2026-09-01 and found 20 labels on 80 rows: 5
`lineage_contradiction`, 13 `rank_inflation` and 2 `label_disagreement`. They were adjudicated as
15 defects, 3 non-defects (`heterocapsa triquetra` / `kryptoperidinium triquetrum`, one organism
under two names, and `darkrods` and `fiber_detritus`), 1 question for taxonomic adjudication and 1
difference of rank treatment. The curation settled 16 of the 20, among them these:

- `Harpacticoida`, the order `harpacticoida` (aphia 1102) in five datasets and the genus
  `euterpina` (aphia 115348) in three, is the order on all eight rows.
- `Creseidae`, the family `creseidae` in `global_uvp5` and `clio pyramidata` (family `cliidae`)
  in three others, is the family on all four rows. Its origin was found on 2026-09-02: one wrong
  `zooscan` row had been copied into `tara_pacific_hsn` and `tara_pacific_manta` by the
  `verbatim` rule of `build_tara_pacific_taxonomy.py`, because the class-dir name matched. It is
  recorded in `RANK_DEPARTURES` in that builder and in section B4 of
  `TARA_PACIFIC_TAXONOMY_RECONCILIATION.md`.
- The buckets `other_living`, which carried `Order=monstrilloida` in `zooscan`, and `filament`, a
  morphology that carried `Class=cyanophyceae` in `zoolake`, have no rank in any dataset now.
- `cladocera`, which `zoocamnet` published as the bivalve genus `cladoceramus`, is `diplostraca`,
  with a lineage down to the class `branchiopoda`, in both datasets.
- Every `Heterocapsa_triquetra` row is `kryptoperidinium triquetrum` (KI-37).

The other ten settled findings were `foraminifera`, `annelida` and `neoceratium` (see the
Consequence paragraph below), `acantharia` (published as `acantharia` and `amphibelone`),
`dinophyceae` (`dinophyceae` and `gonyaulacales`), `nauplii` (`arthropoda` and `copepoda`),
`ornithocercus` (`ornithocercus` and `ornithocercus magnificus`), `penilia` (`penilia` and
`penilia avirostris`), `thecosomata` (`cavolinia inflexa` and `thecosomata`) and `trachymedusae`
(`botrynema` and `trachymedusae`). The adjudication of all 20, with its evidence, is the version of
`LABEL_CONSISTENCY_WAIVERS.json` adjudicated on 2026-09-01, in the file's git history; the curation
removed the 16 waivers it settled. Until 2026-12-12 this entry was *open, wontfix*, and its risk
line read "Document only, and gate a data fix on a golden diff (`HARDEN-01`)."

**Why the existing checks do not catch it.** `verify_taxonomy_ids.py` works *vertically* — it takes
the taxon a row claims and asks WoRMS / NCBI / Wikidata whether the identifiers agree — and groups
its findings by `proposed_label`, which files the two disagreeing rows under *different* taxa and
so never puts them side by side. Both `Harpacticoida` rows passed all 23 of its checks, because
aphia 115348 genuinely *is* Euterpina; it was simply attached to a class directory that says
Harpacticoida. The 2026-07-13 audit's two clean results are on adjacent axes and both still hold
on the curated table: a `(Dataset, Raw_Labels)` pair never maps two ways (0 duplicates), and each
`proposed_label` has exactly one lineage (0 conflicts). The direction nothing tested is
`Raw_Labels` → one taxon *across* datasets.

**Consequence:** where a finding is a defect, this is a ceiling on measured accuracy, not only a
tidiness problem: images in the affected rows carry a taxon or a bucket their folder name does not
support, so a classifier is trained and scored against partly-wrong ground truth. Of the 17 rows
affected now, that can hold for the 10 rows of `actinula`, `aulatractus`, `unknown` and
`crumple sphere`; the 4 rows of `darkrods` and `fiber_detritus` differ only in the name of a bucket,
and the 3 rows of `megalopa` only in whether the label stops at the order `decapoda` or names the
infraorder `brachyura`. When the check was added there were 80, and the affected labels were coarse,
high-count ones (`foraminifera` spanned 9 rows, `annelida` and `neoceratium` 7 each); the curation
settled all three.

**How new findings are handled.** The check is network-free — one pass over the committed CSV —
so CI runs it on every push to `main` and every pull request against it. `uv run pz_verify_labels`
prints the findings no waiver covers and exits non-zero if there is one; `--all` adds the waived
findings and `--json` prints them as JSON. A NEW disagreement (a CSV edit, or a new source dataset
reusing an existing label for a different taxon) arrives unwaived and turns the suite red. A
finding other than bucket naming is a question for the taxonomists: it is waived, with its
reason, until they settle it, and the waiver goes when the finding does.

**Frozen-output risk: data-side.** A correction changes the published label or lineage of the
rows it touches at the next re-sync (KI-33).

---

## KI-33 — the team's manual curation of 2026-12-12: 2,006 of the 2,358 rows reviewed by hand

**Where:** `planktonzilla_taxonomy.csv`, 1,953 of whose 2,358 rows changed;
`utils/apply_taxonomy_curation.py` (console script `pz_apply_curation`), the tool that reproduces
the curation from the sheet, tested by `tests/test_apply_taxonomy_curation.py`; the README section
*Curating the taxonomy table*, which lists the steps that follow a curation.

**Change (2026-12-12, decision of the project team).** The project's taxonomists reviewed the
table as a spreadsheet and handed back a corrected copy, the *curation sheet*. It holds 2,006 rows,
every one of them living, from all 21 datasets, in 20 columns: the table's 19 and an `instrument`
column. Its values were applied as they stand, with nothing guessed, by four rules. The tool's
module docstring states them and is the authoritative version; in short:

- a sheet row replaces the table row with the same `(Dataset, Raw_Labels)` key, every cell taken
  from the sheet, except that `Raw_Labels` keeps the table's bytes (it is the class-directory name
  the build joins on) and a no-break space in the sheet's key matches a plain space;
- a table row that the sheet does not contain keeps its row-level cells: the key,
  `proposed_label`, `plankton`, `living`, `root_class`, `qualifier` and `ecotaxa_ID`;
- the lineage (`Kingdom` to `Species`) and the four authority identifiers belong to the
  `proposed_label`, not to the row, so a row outside the sheet whose label the sheet contains
  takes the sheet's lineage and identifiers for that label, blanks included;
- a column that only the sheet has is reported and not written.

The tool refuses a sheet it would have to guess at (a duplicate key, a key the table does not
have, a missing table column, a row without a label, a flag or a `root_class`, a label given two
lineages or two sets of identifiers, among other things), and it never adds, drops or reorders a
row. It writes the table's own serialisation, so a row that no rule changes keeps its bytes
(KI-12).

It does not check vocabularies: a `qualifier` or `root_class` value that the code does not know is
written as the sheet gives it. Only the tests catch it, `test_ki11_qualifier_vocabulary_complete`
on the whole table and `test_qualifiers_are_all_recognized` and
`test_root_class_uses_the_existing_vocabulary` on the Tara Pacific block (no test checks the
`root_class` vocabulary of the other rows), and that is how the six new qualifiers below reached
`constants.QUALIFIERS`.

**To repeat it.** `uv run pz_apply_curation SHEET` is a dry run that reports what the sheet would
change; `--changes log.tsv` also writes the cell-level change log, and `--write` rewrites the
table in place. `SHEET` is a UTF-8 CSV export of the sheet, which needs nothing extra, or the
`.xlsx` workbook itself, which needs `openpyxl` from the `dev` dependency group. The sheet is not
in the repository. Applied to the table as it stood before (sha256 `95de6c49…`), it reproduces the
committed table byte for byte (sha256 `a3849a72…`), and applying it a second time changes nothing.
Without the sheet, `tests/test_apply_taxonomy_curation.py` checks the committed table from the
other side: it is written in the tool's serialisation, and applying it to itself changes nothing.

**What changed.** 5,545 cells on 1,953 rows. The sheet changed 5,478 cells on 1,921 of its rows
(the other 85 were already identical); the label rule changed 67 cells on 32 rows outside it. By
block, 1,249 of the 1,485 base rows changed, 189 of the 229 `frepj` rows, 37 of the 44
`daplankton` rows and 478 of the 600 Tara Pacific rows. By column: `ecotaxa_ID` 1,528 cells,
`BOLD_ID` 1,278, `NCBI_ID` 563, `wikidata_ID` 488, `aphia_ID` 439, `proposed_label` 336, the seven
rank columns 707 together, `qualifier` 138, `plankton` 54, `living` 7 and `root_class` 7.

- **Flags.** Seven artefact rows became living: the `gelatinous` rows of `global_uvp5`,
  `zoocamnet` and `tara_pacific_hsn` (from the bucket `other`), and four `flowcamnet` rows that are
  now `other_living` (`ball_bearing_like`, `contrasted_blob`, `crumple sphere` and
  `dinophyceae_shape`, from `shape`). That makes 2,020 living rows and 338 non-living (2,013 and 345
  before); `root_class` reads living 2,020, detritus 165, artefact 151 and inert 22 (artefact 158
  before) and still agrees with `living` on every row. 1,999 rows are `plankton=True` (1,957
  before), and 21 living rows are `plankton=False` (56 before).
- **Labels.** 945 distinct `proposed_label` values (907 before). The 1,622 distinct source labels
  (case and whitespace ignored, as in KI-31; 1,627 byte for byte) are unchanged.
- **Identifiers.** Filled cells: `wikidata_ID` 1,923 (1,947 before), `aphia_ID` 1,959 (1,989),
  `NCBI_ID` 1,730 (1,886), `BOLD_ID` 625 (1,858) and `ecotaxa_ID` 599 (1,523). The team removed
  `BOLD_ID` from 1,216 of its rows and kept it on 528; the label rule removed it from 27 more.
  `ecotaxa_ID` now mixes two id spaces (KI-35).
- **Qualifiers.** Six new values — `juvenile` (19 rows), `chain` (19), `colony` (10), `brooding`
  (4), `poor_focus` (3) and `resting_stage` (2) — were added to `constants.QUALIFIERS`, which now
  holds 20.
- **Resolved.** KI-8, KI-9, KI-10 and KI-13, now in `RESOLVED_ISSUES.md`; the `ctenophora` homonym
  of KI-29; and 16 of the 20 label disagreements of KI-31.

**Decisions the sheet did not make, and how they were taken.** Each was taken in applying the
sheet, not given by it, and the team can overturn it.

- The `instrument` column is not written: the table has no such column. It names one instrument
  per dataset — IFCB for `medplanktonset`, `syke_ifcb_2022` and `whoi`; FlowCAM for `flowcamnet`
  and the Bongo and DeckNet deposits of Tara Pacific; ZooScan for `sykezooscan2024`, `zooscan` and
  the HSN and Manta deposits; IFCB/CytoSense/FlowCAM for `daplankton`; and Intelligent microscope
  (`frepj`), UVP5 (`global_uvp5`), UVP6 (`uvp6net`), ISIIS (`isiisnet`), ISIIS-2
  (`planktonset1.0`), microCPICS/CPICS (`jedioceans`), Lensless microscope (`lensless`),
  PlanktoScope (`planktoscope`), ZooCAM (`zoocamnet`) and DSPC (`zoolake`) — so it can be derived
  from `Dataset` if the published schema ever wants it.
- The label rule moved 32 rows outside the sheet along with the label they share with it, and it
  carried removals as well as corrections: 28 of those rows lost an identifier (27 `BOLD_ID` and 4
  `NCBI_ID` cells). Four of the 32 are the `ctenophora` rows the team did not review
  (`planktoscope/part_Ctenophora`, `global_uvp5/tentacle<Ctenophora` and `part<Ctenophora` of the
  HSN and Manta deposits), which moved from the diatom genus to the comb-jelly phylum with the
  eight reviewed rows that had it (KI-29).
- `ecotaxa_ID` of the rows outside the sheet was kept, as the second rule says, so 106 `;`-lists
  and 21 single ids from the legacy crosswalk remain beside the modern ids (KI-35).
- The sheet's key for the `lensless` class `PARAMECIUM  BURSARIA` has a no-break space where the
  table's key has the first of its two plain spaces. The tool matches the two, and the table keeps
  its own bytes.
- The three modules that drafted blocks of the table, `build_frepj_taxonomy.py`,
  `build_tara_pacific_taxonomy.py` and `resolve_frepj_ids.py`, are kept as the record of how those
  rows were first derived and are not run on the table again: their write paths would put drafted
  values back over the curated ones. Each module docstring says which of its calls must not touch
  the committed table.
- The 352 rows outside the sheet were not reviewed; what that leaves open is KI-34.

**What was checked.** The authority snapshot was re-harvested on 2026-12-12 (818 WoRMS, 706 NCBI
and 786 Wikidata identifiers, all resolved) and the findings regenerated: 1,530 findings, 18 ERROR,
205 WARN and 1,307 INFO, against 2,331 (59, 718 and 1,554) on the snapshot of 2026-08-29.
`AUTHORITY_WAIVERS.json` was re-adjudicated the same day and holds 18 waivers, one per ERROR,
against 59 before. The label-consistency check finds 7 disagreements on 17 rows, against 20 on 80
(KI-31), and `LABEL_CONSISTENCY_WAIVERS.json` was re-adjudicated with it. The values the tests pin
on the table were re-measured and updated with the curation, in
`tests/test_taxonomy_known_issues.py`, `test_taxonomy_label_consistency.py`,
`test_taxonomy_authority_crosschecks.py`, `test_frepj_taxonomy_coverage.py` (with the digest in
`tests/fixtures/frepj/pre_frepj_taxonomy.sha256`), `test_daplankton_taxonomy_coverage.py`,
`test_tara_pacific_taxonomy.py` and `test_sankey.py`. With `test_taxonomy_lookup_equivalence.py`,
whose pins held unchanged, these are the modules the tool's docstring lists, and a later curated
sheet is checked against all of them.

**What was not done.** Nothing was re-synced, rebuilt or published. The datasets and models on
HuggingFace Hub are still frozen and keep the pre-curation taxonomy. Because the golden-diff
harness does not exist (caveat 1 at the top of this file), the curation re-baselined the values
the tests pin without a diff against the published reference. A re-sync is step 4 of the README
section: `uv run pz_planktonzilla base=hub sources=[]`, pushed to a new `push_revision`, and then
the Sankey counts regenerated with
`uv run pz_sankey --dataset-repo project-oceania/planktonzilla-17M --save-samples samples.json`,
which reads the Hub repository's default branch and so returns curated labels only once that
branch serves the re-synced data.

A re-sync need not come from step 4. Every `pz_planktonzilla` run with a `base` re-reads the
taxonomy of the rows it carries over, because `sync_taxonomy` defaults to `true`
(`configs/planktonzilla.yaml`; the deprecated `pz_update_planktonzilla` has the same default in
`configs/update_planktonzilla.yaml`), and the rows it rebuilds always take the current table. A run
that only lands a pending source therefore brings the curation to the 15 published sources as well,
and pushing it (`push_to_hub=true`; the default is `false`) publishes it. With `sync_taxonomy=false`
the run mixes the two tables instead: the sources it rebuilds take the curated values, and the rows
it carries over keep the published ones, so one `proposed_label` can end up with two lineages, and
under two class names in the plankton-only training set. Rebuilding only `medplanktonset` or only
`planktoscope` splits 4 labels over two class names, only `flowcamnet` 3, any one of eight other
published sources 1, and `jedioceans`, `lensless`, `sykezooscan2024` or `zoolake` none; rebuilding
only `planktoscope` also gives `ctenophora` two lineages, through its non-plankton row
`part_Ctenophora`. A build records which table it used (the plan prints the table's path and
sha256, and the saved dataset keeps them in `DatasetInfo.description`, with the rows the table was
applied to); nothing checks it, and `push_to_hub` does not carry that line to the Hub.

`project-oceania/planktonzilla-frepj`, the FREPJ-Z dataset published on its own, was built from the
table before the curation, which changed 189 of its 229 rows; checked against the curated table,
that build fails the VAL-02 hard gate of `frepj_validate.py` (Overlap & Fidelity: 58 of 229 classes
consistent), while a build from the curated table passes it. It has to be rebuilt from the curated
table and validated again before it joins the composite.

What a re-sync would change, weighted by the committed `samples.json` (1,135 count entries and
17,404,047 images of the 15 published sources): 1,249 of the 1,485 rows of those sources change at
least one of the 16 published columns (`living` is not one of them), and 288 their label or
lineage. A count entry is keyed by dataset, label and `root_class` and can stand for several rows,
so the share of images is a range: between 21.6% (3,760,648 images) and 29.5% (5,129,935) get at
least one new published value — the lower bound counts the entries all of whose rows change, the
upper one those with at least one — and between 3.8% (667,884) and 15.4% (2,686,677) a new label
or lineage. Until the re-sync, `pz_sankey` run on the curated table skips 76 entries (302,182
images, 1.74%) with a warning, because no row has their label and `root_class` any more, and draws
61 more (272,638 images, 1.57%) under their pre-curation label, with the lineage that label has in
another dataset. On the pre-curation table it skips none.

A re-sync before the taxonomists answer KI-31 and KI-34 to KI-37 publishes those entries as they
stand. In the 15 published sources that is:

- the rank gaps of 37 of the 49 rows of KI-36;
- the value 840627 on 3 of its 5 rows (KI-35);
- 89 of the 106 plankton rows with no kingdom, 21 of the 25 look-alike rows and 8 of the 11 living
  rows without a qualifier (KI-37);
- the three findings of KI-31 that are new with the curation (`aulatractus`, `crumple sphere` and
  `megalopa`), on 7 rows;
- 58 of the 85 rows left on a label the reviewed rows abandoned (KI-34).

A re-sync also changes the plankton-only training set. `gen_planktonzilla_only_plankton.py` builds
it from the composite it downloads from the Hub, with no option for a local copy or a revision, so
none of the following happens before the Hub serves curated data:

- **The class vocabulary.** Over the 15 published sources the build has 566 classes instead of 599
  (820 instead of 850 over all 21; section 2.6 of `docs/TAXONOMY_REPRESENTATION.md`), and 507 of
  the 528 class names the two vocabularies share get a new integer id. A classifier trained on it
  has 566 outputs, and its class ids are not those of the released models:
  `planktonzilla/dataset.py` builds `id2label` from the class names.
- **The class with an empty name** (KI-37), which then holds 89 rows of the published sources
  instead of 4. The CLIP export writes an empty caption for its images, and the validation in
  `planktonzilla/clip_train/train.py` scores that empty text as one more class; the zero-shot
  evaluation in `notebooks/01. Metrics_paper.ipynb` prompts it as "a photo of a " and counts it as
  one more taxon at every rank; a classifier trained on the build has a class named "" at id 0.
- **`scripts/train_clip.sh`**, which hardcodes the size of the CLIP export
  (`shard_{00000..01771}` and `--train-num-samples 1771611`). The plankton set changes: 37 rows of
  the published sources enter it and 6 leave it.

**Frozen-output risk: none (17M) / HIGH at re-sync.** Nothing published has changed. A re-sync
changes the published labels, lineages, flags and identifiers of the rows above at once. By caveat 1
at the top of this file a HIGH-risk change waits for the golden-output diff, which does not exist
yet; whether to build it first or to re-sync without it is the maintainers' decision, and it is
recorded here when it is taken.

*Recorded 2026-12-12 with the curation.*

---

## KI-34 — 352 rows the curation did not review; 85 still carry a label the reviewed rows left

**Where:** the 352 rows of `planktonzilla_taxonomy.csv` that the curation sheet of KI-33 does not
contain: 338 non-living rows (every row of the sheet is living) and 14 rows that the table marks
living. Pinned by `test_ki34_living_rows_the_curation_sheet_omits` and
`test_ki34_labels_the_reviewed_rows_left_live_on_outside_the_sheet`.

**Today:** these rows kept their row-level values, and they took a new lineage or new identifiers
only where they share a label with the sheet: 132 of them do (25 labels), and 32 of those changed
(KI-33). The other 220 carry labels the sheet does not have. Two things follow.

*The 14 living rows nobody reviewed.* The sheet held every other living row.

| row | `Dataset` / `Raw_Labels` | `proposed_label` | note |
| --- | --- | --- | --- |
| 86 | `uvp6net` / `dead<house` | `appendicularia` | `ecotaxa_ID` a legacy list (KI-35) |
| 115 | `jedioceans` / `LClass_crus_doubt` | `arthropoda` | qualifier `like` |
| 164 | `planktoscope` / `frustule` | `bacillariophyceae` | |
| 618 | `global_uvp5` / `Echidnophaga` | `echidnophaga` | a flea genus (… > siphonaptera > pulicidae) |
| 636 | `global_uvp5` / `like<egg` | `egg` | `plankton=False`; `ecotaxa_ID` a legacy list |
| 774 | `global_uvp5` / `helix` | `helix` | the land-snail genus (mollusca > gastropoda > stylommatophora > helicidae) |
| 891 | `jedioceans` / `LClass_multiple` | `mix` | `plankton=False` |
| 1095, 1096, 1985 | `planktoscope`, `whoi`, `tara_pacific_decknet` / `pollen` | `pollen` | `plankton=False`, no lineage |
| 1248 | `jedioceans` / `LClass_shell` | `shelleyomorpha` | a millipede genus (diplopoda > polydesmida > paradoxosomatidae), `plankton=False` |
| 1339 | `global_uvp5` / `unknown` | `thecofilosea` | a cercozoan class under the bucket name `unknown` (KI-31) |
| 1348, 1349 | `jedioceans` / `LClass_Barnacle_exuviae`, `LClass_Pa.37.Barnacle_exuviae` | `thecostraca` | the reviewed barnacle rows are `cirripedia` |

*Labels the reviewed rows left.* A row outside the sheet keeps its own `proposed_label`, so a label
the team moved every reviewed row away from lives on in the rows it did not review. Seven labels
do, on 85 rows (52 artefact, 29 detritus, 4 living); `pz_apply_curation` lists them when it applies
the sheet to the pre-curation table.

| label | rows outside the sheet | `root_class` | what the reviewed rows became |
| --- | --- | --- | --- |
| `other` | 36 | 28 artefact, 8 detritus | `other_living` (9), `gelatinous` (3) |
| `shape` | 24 | artefact | `other_living` (4) |
| `arthropoda` | 15 | 14 detritus, 1 living | `crustacea` (20) |
| `chromista` | 5 | detritus | `rhizaria` (13), `benthic_algae` (4), `harosa` (3), `rhizaria_like` (2), nine others (1 each) |
| `hexapoda` | 2 | detritus | `insecta` (3), `chaeteessa` (1) |
| `thecostraca` | 2 | living | `cirripedia` (10) |
| `thecofilosea` | 1 | living | `phaeodaria` (3), `phaeodaria_like` (1) |

*Also on these rows.*

- `BOLD_ID` 20 is on the 15 `arthropoda` rows and the 2 `hexapoda` rows (`wing` of the HSN and
  Manta deposits); of the ten identifiers still shared by two labels it is the only one outside the
  association labels of KI-37 (`IDS_ON_TWO_LABELS` in `tests/test_taxonomy_known_issues.py`). In
  the authority snapshot BOLD 20 is claimed by the Wikidata item of the phylum Arthropoda, and the
  item of the class Hexapoda claims no BOLD id.
- `echidnophaga` (row 618) has an `aphia_ID`, 112045, that WoRMS gives to a foraminiferan genus
  named Siphonaptera, a homonym of the flea order; the authority check reports 5 lineage
  contradictions on it, waived as a wrong identifier (`defect_wrong_identifier`). Should the
  identifier go, and is the flea genus what the `global_uvp5` class `Echidnophaga` holds at all?
- `like<egg` and `LClass_multiple` are living rows flagged `plankton=False`, the shape KI-10 was
  about; `test_ki10_residual_plankton_flag_splits` pins them (KI-10 itself is in
  `RESOLVED_ISSUES.md`). Should they follow the reviewed living rows of their labels, the 17 `egg`
  rows and the 2 `mix` rows, which are all `plankton=True`?
- Should `helix` (row 774) keep the land-snail genus, with its lineage and four identifiers, or
  follow the reviewed row beside it, `global_uvp5/Helix aspersa` (row 775), which the team made
  `unclassified`, living and `full_body`, with no lineage and no identifier?
- `crumple sphere` is `other_living` on its reviewed row and `shape` on three rows here (KI-31).
- The `ecotaxa_ID` values here are legacy ones (KI-35).

**Exit condition.** The taxonomists review the 14 living rows, or mark them non-living, and say what
the 85 rows on the seven labels should carry. The question differs by label:

- The reviewed rows of `other` and `shape` became living buckets (`other_living`, `gelatinous`),
  while the 60 rows left on the two labels are artefact or detritus: do the bucket names `other` and
  `shape` stay on them?
- The 21 detritus rows of `arthropoda` (14), `chromista` (5) and `hexapoda` (2) are parts of
  organisms (qualifier `part` or a `part_…` value) under a taxon's name: do they take the label the
  reviewed rows moved to (`crustacea` for `arthropoda`; `insecta` or `chaeteessa` for `hexapoda`;
  one of 13 labels for `chromista`), or keep the one they have?
- The 4 living rows (115, 1339, 1348 and 1349) are among the 14 above.

Each answer changes the table, the pin on the rows it concerns and this entry, in one change.

**Frozen-output risk: data-side.** These rows publish what they published before, apart from the
32 the label rule moved; a decision on them changes their published values at the next re-sync
(KI-33).

---

## KI-35 — `ecotaxa_ID` mixes two id spaces and is no longer one value per label

**Where:** the `ecotaxa_ID` column of `planktonzilla_taxonomy.csv`. Pinned by
`test_ki35_ecotaxa_id_mixes_two_id_spaces`.

**Today:** before the team's manual curation of 2026-12-12 (KI-33) the column held one id space, a
legacy crosswalk: 1,523 filled cells (925 single ids and 598 `;`-lists), 264 distinct values, all
between 21 and 766 except 58496 on `daplankton/Apocalathium_malmogiense` (row 1715, blank now), and
one value per `proposed_label`. On the rows it reviewed the team blanked the legacy values and wrote
new ones on 472 rows: the 464 Tara Pacific rows of the sheet and eight others, the `tripos furca`
and `tripos fusus` rows of `flowcamnet`, `medplanktonset` and `planktoscope`,
`planktoscope/Neoceratium geniculatum` (93068) and `flowcamnet/Neoceratium pentagonum` (92617). They
are EcoTaxa taxon ids, except 840627, which is none, and one of them, 31583, names a deprecated
taxon (below). Whether they are meant as the taxon the images were annotated with or as the taxon
EcoTaxa uses today is not recorded; it is the question of the exit condition. No reviewed row kept
its legacy value. The 352 rows outside the sheet kept theirs, 106 lists and 21 single ids. The
column now holds 1,759 blanks, 493 single ids and 106 lists.

The two spaces cannot be told apart by value. The legacy ids still in the table run from 111 to
750 (47 distinct values); the modern ones from 5 to 840627 (290 distinct), four of them below 1000
(5, 233, 342 and 849). No value occurs in both. A modern id names an EcoTaxa taxon, not a
`proposed_label`, so 43 labels now carry more than one id (178 if a blank counts as a value);
before the curation none did (9 if a blank counts).

- **Against the Tara Pacific class map.** 458 of the 464 Tara Pacific ids equal the EcoTaxa taxon
  id from which the committed `tara_pacific_classes.tsv` names the row's class directory. The six
  that differ: Bongo `Acantharea`, 93382 (map 11762); Bongo `Neoceratium pentagonum`, 92617 (map
  31583); `Neoceratium fusus<Neoceratium` of Bongo and DeckNet, 92600 (map 31593); and
  `Neoceratium furca<Neoceratium` of Bongo and DeckNet, 840627 (map 31594). A lookup in EcoTaxa on
  2026-12-12 found 93382 to be Acantharia, which replaces the deprecated 11762, and 92617 (Tripos
  pentagonus) and 92600 (Tripos fusus) to be the active names for the deprecated Neoceratium taxa
  31583 and 31593, and 31594 to be the deprecated Neoceratium furca.
- **840627 named no EcoTaxa taxon in the lookup of 2026-12-12.** It is on all five `tripos furca`
  rows (`flowcamnet`, `medplanktonset`, `planktoscope` and the Bongo and DeckNet deposits), and it
  is the WoRMS id of Tripos furca, which their `aphia_ID` cell holds as 840627.0. Nor did the lookup
  find a taxon 459, the legacy value of those rows.
- **One taxon, three values.** `tripos pentagonus` carries 92617 on `flowcamnet` (row 1430) and
  Bongo (row 1806), 31583 on DeckNet (row 1946), and nothing on `medplanktonset` (row 1431) and
  `planktoscope` (row 1432).
- None of the 136 Tara Pacific rows outside the sheet (135 non-living rows and the DeckNet
  `pollen` row) carries the id the class map gives its class directory: they kept what they had, a
  legacy value on 47 and a blank on 89.

**What the mix does downstream.**

- **A check that expects one value per label.** Part B of the VAL-02 gate of `frepj_validate.py`
  compares a FREPJ class's identifiers with those the other datasets give its label, and only when
  they give exactly one set; otherwise it skips the class without saying so. On the curated table
  177 labels have more than one set in the other datasets (none before), all through `ecotaxa_ID`.
  On a build from the curated table, Part B skips 8 FREPJ classes for that reason, under
  `calanoida`, `copepoda`, `cyclopoida`, `harpacticoida` and `ostracoda` (it skipped none before
  the curation), and checks 19 (28 before); the gate still reports 229 of 229 classes consistent.
- **Readers that guess the column's type.** `generate_planktonzilla.build_taxonomy_lookup`,
  `frepj_validate._build_taxonomy_lookup` and `extract_taxon_ids.load_unique_taxa` read the table
  with polars' type inference, which looks at the first 100 data rows. They read `ecotaxa_ID` as
  text only because 12 of those rows hold a `;`-list (62 before the curation). If those become
  single ids, all three raise a `ComputeError` at the first list further down, and the pre-flight
  check of `pz_planktonzilla` (`check_taxonomy_csv`) reports the table as unparseable.
  `verify_taxonomy_ids.py` reads every column as text and is not affected. KI-7 records what the
  same inference does to a column that holds no list at all.

**Exit condition.** The team decides what the column holds, and the table, the pin and this entry
change together. Three answers are open:

- (a) the EcoTaxa taxon the images were annotated with. On the Tara Pacific rows that is the id
  `tara_pacific_classes.tsv` records, so six rows go back to it: Bongo `Acantharea` (row 1766) to
  11762, Bongo `Neoceratium pentagonum` (row 1806) to 31583, the two `Neoceratium fusus<Neoceratium`
  rows (1807 and 1948) to 31593 and the two `Neoceratium furca<Neoceratium` rows (1808 and 1949) to
  31594;
- (b) the taxon EcoTaxa uses today. DeckNet `Neoceratium pentagonum` (31583, row 1946) is replaced,
  and the class-map ids this entry reports no lookup for are checked, among them the genus
  `Neoceratium` (18758, rows 1777, 1918 and 2200), `Neoceratium candelabrum` (31601, rows 1809 and
  1950) and `Neoceratium geniculatum` (93068, on row 2016 and on the `planktoscope` row 1417);
- (c) one value per label, as before the curation.

Under (a) the two Tara Pacific `tripos furca` rows take 31594 from the class map; under (a) or (b),
which id replaces 840627 on the other three (rows 1411, 1412 and 1413), and under (b) on all five?
Do the 1,534 reviewed rows that are now blank get an id? 1,056 of them held a value before, all
legacy values but one: 58496 on `daplankton/Apocalathium_malmogiense` (row 1715), which the
resolution of 2026-08-27 had matched to a species-level EcoTaxa node leading back to the row's
AphiaID (1380043). Was its removal intended? And are the 127 legacy values on rows outside the sheet
converted or blanked? Until the team decides, a consumer cannot tell from a value which space it
comes from.

**Frozen-output risk: data-side.** `ecotaxa_ID` is a published column; the published dataset still
carries the legacy values of its 15 sources until the next re-sync (KI-33).

---

## KI-36 — 49 rows leave a rank blank above a populated one

**Where:** 49 rows under 23 labels, all living and all reviewed by the team, 8 of them Tara Pacific
rows. Pinned by `test_ki36_rank_gaps` (`RANK_GAPS`).

**Today:** before the team's manual curation of 2026-12-12 (KI-33) every lineage filled the rank
columns from `Kingdom` down without a gap. Now 49 rows skip at least one rank:

- **`Order` only, 41 rows.** 39 rows under the family `chaetocerotaceae` have no `Order`, where the
  superorder `chaetocerotanae` used to sit in that column: 33 `chaetoceros` rows (the genus on 16,
  eleven species on 16, and the association label `chaetoceros inter. calothrix` on 1) and 6
  `bacteriastrum` rows. `azadinium caudatum` (row 153) had `dinophyceae` there, and
  `branchiostoma lanceolatum` (row 2221, Manta) had `amphioxiformes`.
- **`Order` and `Family`.** `levanderina fissa` (row 1741, `daplankton`) and `lithoptera` (row 5).
- **`Class` and `Order`.** `katablepharis remigera` (rows 817 and 1739), which had `cryptophyta`
  and `kathablepharidacea` there.
- **`Class`, `Order` and `Family`.** `mediopyxis` (row 874) and `pseliodinium fusus` (row 1124).
- **`Family` only.** `pseudochattonella farcimen` (row 1126), which had `florenciellales` there,
  and `sticholonche` (row 1296).

Rows 153, 817 and 1126 are three of the four rows of the resolved KI-8, and row 1739 is the
`daplankton` row of the species of row 817: the team repaired them by blanking the slot the stray
name sat in, and on rows 817 and 1739 the `Order` below it as well.

**What the authorities show.** In the authority snapshot WoRMS has a placeholder or nothing at
every gap: *Chaetocerotanae incertae sedis* as the order of Chaetoceros and Bacteriastrum,
*Dinophyceae incertae sedis* as the order of Azadinium and of Levanderina (which has no family
either), *Acantharia incertae sedis* as the order of Lithoptera (no family), *Cryptophyta
incertae sedis* as the class of Katablepharis (no order), *Dinoflagellata incertae sedis* as the
class of Pseliodinium (no order or family) and *Florenciellales incertae sedis* as the family of
Pseudochattonella; it gives Branchiostoma no order, Sticholonche no family, and Mediopyxis only its
phylum, Bacillariophyta. NCBI fills several of them: the order Chaetocerotales for Chaetoceros and
Bacteriastrum, Gonyaulacales for Azadinium, Amphioxiformes for Branchiostoma, Cryptophyceae and
Kathablepharidacea for Katablepharis, Thalassiosirophyceae, Lithodesmiales and Lithodesmiaceae for
Mediopyxis, Dinophyceae, Gymnodiniales and Ceratoperidiniaeceae for Pseliodinium; it gives
Levanderina a class only and Pseudochattonella no family. So the blanks match WoRMS. The question
for the taxonomists is whether a blank is how they want "no accepted taxon at this rank" recorded,
or whether the column should hold the WoRMS placeholder or the NCBI name.

**What a gap does downstream.** The training label of `gen_planktonzilla_only_plankton.py` joins
the populated ranks of a row, so a gap drops a rank from the label rather than failing. Read by
position, such a label puts names at the wrong rank: the per-rank metrics of
`notebooks/01. Metrics_paper.ipynb` take the first n words of a class name as its path down to the
n-th rank, which goes wrong in 22 class strings, 19 of them among the 566 classes of a plankton-only
build of the 15 published sources (none of the 599 before). A confusion between two `chaetoceros`
species then also counts as a genus error: genus F1 0.0, where the class names of v1.0 give 1.0.
The Sankey diagram draws a ribbon that skips the empty column and continues at the next populated
rank; `tests/test_sankey.py` pins the bundled table at 38 such ribbons under 22 lineages, carrying
the 49 rows (`RIBBONS_WITH_A_HOLE`, in `test_the_bundled_taxonomy_builds_a_consistent_payload`),
and `test_a_rank_gap_is_encoded_as_absent_in_the_middle_of_a_ribbon` covers the generator's side.

**Exit condition.** The taxonomists say how a rank with no accepted taxon is recorded: a blank, the
WoRMS placeholder or the NCBI name. The answer changes the 49 rows, `RANK_GAPS` in
`tests/test_taxonomy_known_issues.py`, `RANK_GAP_ROWS` in `tests/test_tara_pacific_taxonomy.py` (the
8 Tara Pacific rows), `RIBBONS_WITH_A_HOLE` in `tests/test_sankey.py` and this entry, in one change.

**Frozen-output risk: data-side.** Filling a gap changes the lineage, and the training label, of
its rows at the next re-sync (KI-33).

---

## KI-37 — Open questions in the reviewed rows

**Where:** rows the team reviewed in its manual curation of 2026-12-12 (KI-33): what the curation
left or introduced there. Pinned by the four `test_ki37_*` tests, by `IDS_ON_TWO_LABELS` and
`test_ki10_residual_plankton_flag_splits` in `tests/test_taxonomy_known_issues.py`, and by waivers
in `AUTHORITY_WAIVERS.json`, as each item says. Three of the seven findings of the label-consistency
check lie wholly in reviewed rows, `actinula`, `aulatractus` and `megalopa`; they are recorded with
the other four under KI-31 and pinned by their waivers in `LABEL_CONSISTENCY_WAIVERS.json`.

**Today:** the sheet's values were applied as they stand, with nothing guessed, so each item below
is a question for the taxonomists, not a correction to make here.

- **Three taxa under two parents.** `arcellinida` is under the class `tubulinea` on 2 rows and
  `lobosa` on 1; `daphniidae` under the order `anomopoda` on 21 rows and `diplostraca` on 1; and
  `chydoridae` under `anomopoda` on 17 and `diplostraca` on 1. The odd row is a `frepj` row each
  time: `centropyxis discoides` (row 1710), `scapholeberis smirnovi` (row 1527) and
  `leydigia cliata` (row 1505). Each has the parent its source label spells out, but the rows beside
  it spell it out too: the `frepj` genus row `centropyxis` (row 1711), which the curation moved to
  `tubulinea`, spells out Lobosa, and all 50 `frepj` rows of `chydoridae`, `daphniidae`,
  `bosminidae` and `sididae` spell out Diplostraca, 48 of them under `anomopoda` or `ctenopoda`.
  Should the three rows follow the other rows of their taxon? `chydoridae` is new with the curation:
  all 18 of its rows were under `diplostraca`, and the curation moved 17. Before the curation four
  taxa had two parents, `arcellinida`, `bosminidae`, `daphniidae` and `sididae`. Counted by name
  across the rank columns, as the pin counts, nine did; the other five because the name stood at
  more than one rank, four through the rank-column contamination of the resolved KI-8
  (`bacillariophyceae`, `cryptophyta`, `dinophyceae` and `florenciellales`) and `ctenophora` through
  the homonym of KI-29. Pinned by `test_ki37_three_taxa_have_two_parents`.
- **Association labels.** Three labels name a diatom with its epibiont or symbiont and carry one
  partner's identifiers and lineage: `chaetoceros inter. calothrix` and `climacodium crocosphaera`
  the diatom's, `chaetoceros inter ciliate` the ciliate's. Each therefore shares three identifiers
  with another label (`IDS_ON_TWO_LABELS`), and the authority check reports nine name mismatches,
  waived as `association_label`. Two of the three sharings are new: the two `chaetoceros` labels
  had no identifiers before, while `climacodium crocosphaera` had them and lost its `BOLD_ID`. Its
  label also drops the `inter.` of its source label, `Climacodium inter. Crocosphaera`, and reads
  like a binomial. Elsewhere the same kind of folder is labelled by its host: the four
  `Rhizosolenia inter. Richelia` rows and `tara_pacific_bongo/rhizosolenia inter richelia tmp i` are
  `rhizosolenia`, and `planktoscope/Chaetoceros inter epibiont` is `chaetoceros`. Which convention
  should the table follow: the host's label alone, as for `rhizosolenia` and
  `chaetoceros`; an association label with the lineage and identifiers of one partner, and then
  which partner; or an association label with no identifiers? And is `climacodium crocosphaera` the
  label meant for `Climacodium inter. Crocosphaera` (rows 385 and 2004)?
- **Look-alike labels.** 18 labels ending in `_like`, on 25 rows, are new. Each stands for a
  look-alike: its rows have the qualifier `like`, no lineage and, one row apart, no authority
  identifier (three carry an `ecotaxa_ID`).
  The exception is `medplanktonset/Tripos_muelleri-like`, labelled `tripos_muelleri_like`, which
  carries the identifiers of *Tripos muelleri* itself (Q2185166, aphia 495363, NCBI 2283694) and no
  rank; the authority check reports three name mismatches on it, waived as a defect of the row's
  own cells (`defect_csv_cell`). Pinned by `test_ki37_one_label_has_identifiers_but_no_lineage`.
  Four rows have the qualifier `like` without such a label: `isiisnet/Appendicularia_like_body`,
  `zoolake/maybe_cyano`, `planktonset1.0/shrimp-like_other`, and `jedioceans/LClass_crus_doubt`
  outside the sheet (KI-34). Should `tripos_muelleri_like` drop the three identifiers, like the
  other 24 rows, or keep them and become `tripos muelleri` with the qualifier `like` and the lineage
  of the species? Is a blank lineage meant for every look-alike row, which leaves all 25 with no
  kingdom? And should the three reviewed rows with the qualifier `like` and no `_like` label follow
  the convention?
- **Taxa whose rank has no column.** `alciopini` (row 2202, Manta) is the tribe Alciopini (WoRMS
  932, inside the family Phyllodocidae): its lineage stops at the family `phyllodocidae`, and its
  Wikidata item, Q3920721, is the family Alciopidae, the name and rank Wikidata keeps for that same
  WoRMS record; the authority check reports the name mismatch, waived as `nomenclature_drift`. The
  `global_uvp5` folder `Alciopidae` (row 1070) is `phyllodocidae`. The same shape recurs:
  `megalopa` as `brachyura`, an infraorder (KI-31); `hydrachnidia` (`jedioceans` rows 1443 and
  1444, `frepj` row 1485), the water mites, a suborder in WoRMS, with a lineage down to the order
  `trombidiformes` and aphia 738272 as its only identifier; `bdelloidea` (`frepj` row 1583), a
  subclass, with a lineage down to the class `eurotatoria`; and `thermocyclops crassus crassus`
  (`frepj` row 1571), the nominal subspecies, with `Species` holding `crassus`. How should such a
  taxon be recorded? For `alciopini` in particular, should row 2202 keep the family item
  Q3920721, take a Wikidata item for the tribe if there is one, or carry no `wikidata_ID`?
- **One source class, two taxa.** `syke_ifcb_2022/Cryptophyceae-Teleaulax` (row 1313) is now the
  class `cryptophyceae`, and `daplankton/Cryptophyceae_Teleaulax` (row 1724), which copied that row,
  is still the genus `teleaulax`; both rows were reviewed. The two spellings are not one
  `Raw_Labels` group, so the check of KI-31 does not compare them. Which taxon is the source class,
  the class `cryptophyceae` or the genus `teleaulax`? Pinned by
  `test_ki37_two_spellings_of_one_source_label_publish_two_taxa`.
- **Eleven living rows have no qualifier;** every living row had one before. The three `gelatinous`
  and four `other_living` rows that became living (KI-33) kept the blank qualifier of a non-living
  row, and four `seaweed` rows were `full_body`: rows 1016, 1032 and 2139 (`gelatinous`), 1229,
  1230, 1231 and 1234 (`other_living`), and 1223, 1224, 2137 and 2304 (`seaweed`). Which qualifier
  should they carry? Pinned by `test_ki37_living_rows_with_a_blank_qualifier`.
- **`filament`** is a living, plankton, `full_body` row in `zoolake` (row 489, reviewed) and a
  detritus row in `global_uvp5` and `uvp6net` (rows 707 and 708, outside the sheet). It is the only
  source label published under one `proposed_label` with two values of `root_class`; none was
  before. Is one label meant to cover the living filament and the detritus bucket?
- **Fish eggs.** The four rows of the resolved KI-10 and the egg row beside them are all
  `plankton=True` with the qualifier `egg` now, and read five ways: `zoocamnet/egg_Engraudilae`
  (row 389) is the family `engraulidae` with a full lineage; `zoocamnet/egg_Sardina` (row 390) the
  genus `sardina`, family `alosidae`, with an aphia id and no other identifier;
  `global_uvp5/egg unkn temp<Engraulidae temp` (row 645) is labelled `actinopterygii` and carries
  that class's identifiers (Q127282, aphia 10194, NCBI 7898) but a lineage that stops at the phylum
  `chordata`; `global_uvp5/egg 1 temp` (row 646) is `egg`, with no lineage; and
  `global_uvp5/egg unkn temp<Sardina temp` (row 388), the family `clupeidae` before, has no lineage
  and the label `egg unkn temp<sardina temp`, the only `proposed_label` in the table with a
  character other than a lowercase letter, a digit, a blank, `_`, `.` or `-`. Which reading is meant
  for a fish egg, and is `egg unkn temp<sardina temp` the label meant for row 388?
- **Fish larvae.** The `planktonset1.0` fish larvae are now the phylum `chordata` on five rows,
  the leptocephali among them, where four were `teleostei` and one `leptocephalus` before, and the
  family `myctophidae` on one; all six are `plankton=True` now, and were `plankton=False` before.
  Whether the phylum is the rank meant for the five is the question.
- **Diatoms under two readings of the phylum.** 267 rows have the diatom class `bacillariophyceae`
  under the phylum `heterokontophyta`; 19 rows have the phylum `bacillariophyta` and no class (18
  labelled `bacillariophyta`, and `mediopyxis`, KI-36). 4 such rows existed before. The authority
  snapshot of 2026-12-12 has both readings in WoRMS itself: Chaetoceros (148985) under the phylum
  Heterokontophyta and the class Bacillariophyceae, Mediopyxis (345484) directly under the phylum
  Bacillariophyta (148898). Is one reading meant for every diatom row, and which?
- **Living rows flagged `plankton=False`:** 21 (56 before): `benthic_algae` 4, `seaweed` 4,
  `insecta` 3, `pollen` 3, `chordata` 2, `cnidaria` 2, and `egg`, `mix` and `shelleyomorpha` 1
  each. On two labels the flag splits living rows of one qualifier: adult fish (`chordata`:
  `jedioceans/LClass_32.1Adult_Fish` and `zoolake/fish`) and polyps (`cnidaria`:
  `jedioceans/LClass_31.Polyp` and `jedioceans/LClass_Polyp`), which reads as a statement about the
  specimen; `test_ki10_residual_plankton_flag_splits` pins them with the two rows of KI-34. Is the
  flag meant per kind of specimen, as these rows read, or per label?
- **AphiaIDs that WoRMS does not mark accepted.** The authority check reports 34
  (`worms_status_not_accepted`, WARN). WoRMS has not assessed 27 of the names, among them
  `eucampia cornuta`, the label of rows 664 and 945. Row 945, one of the rows of the resolved KI-8,
  was `neomoelleria cornuta` (aphia 1324082) before the curation. In the snapshot of 2026-12-12,
  WoRMS's record of *Eucampia cornuta* (248058) gives *Neomoelleria cornuta* (1324082) as the valid
  name, and the snapshot of 2026-08-29 lists 1324082 as accepted. Should both rows stay
  `eucampia cornuta`, or become `neomoelleria cornuta` with 1324082? Of the other seven, WoRMS
  records `eurytemora affinis` (104872), `megacyclops viridis` (157736) and `sinocalanus tenellus`
  (355664), three `frepj` species, as alternative representations of their nominal subspecies, whose
  valid ids are 1416974, 729868 and 1458694; `sessilia` (106033), `tripos geniculatus` (841242, two
  rows) and `tripos horridus` (837453) as uncertain; and `echidnophaga` (112045) as unaccepted,
  outside the sheet (KI-34). Should the three species keep their ids or take those of the nominal
  subspecies, and should the three uncertain names keep theirs?
- **Plankton rows with no kingdom.** 106 rows flagged `plankton=True` have no `Kingdom`, and in
  fact no rank at all (5 rows before), under 66 labels; all are living rows the team reviewed,
  `egg` (17 rows) and `other_living` (14) the largest. The plankton-only training set of
  `gen_planktonzilla_only_plankton.py` filters on `Kingdom != ""`, but the published dataset
  stores a blank as `None`, which passes that filter, so these rows would form one class with an
  empty name, as section 2.6 of `docs/TAXONOMY_REPRESENTATION.md` records; 89 of them are rows of
  the 15 published sources. Is `plankton=True` meant for rows with no lineage, or should each of
  them get at least a kingdom?
- **Smaller questions.**
  - `frepj/…Chaoborus,Sp._unk_larva_stage` (row 1707) is the order `diptera`, with the identifiers
    of the order, while `zoolake/chaoborus` (row 312) stays the genus. The source label names the
    family Chaoboridae and the genus Chaoborus. Before the curation both rows were the genus and
    carried aphia 118088, which is the WoRMS record of the order Diptera; the curation removed that
    id from row 312 and moved row 1707 to the order. Is the order meant for row 1707, or the genus,
    like row 312?
  - Six `frepj` rows have a full lineage and no authority identifier: `leydigia cliata` (row 1505),
    `diaphanosoma nipponica` (1540), `diacyclops biscuspidatus` (1561), `asplanchna sieboldi`
    (1605), `diurella dixon-nuttalli` (1692) and `centropyxis discoides` (1710). All but
    `diurella dixon-nuttalli` carried the WoRMS, Wikidata and NCBI identifiers of their genus before
    the curation, which removed them; `diurella dixon-nuttalli` never had any. Should these rows get
    identifiers of their species, and are the source spellings the names meant?
    `diurella dixon-nuttalli` also keeps the genus `diurella`, while its three sibling rows (1691,
    1693 and 1694) moved to `trichocerca`: should it follow them?
  - `cyphonautes`, the larva of several bryozoan genera (HSN and Manta rows 2105 and 2262), is the
    genus `electra` (`larvae`), and `phyllosoma`, the larva of spiny and slipper lobsters (HSN row
    2115), is the genus `panulirus` (`full_body`); they were `bryozoa` and `achelata` before. The
    same larva as the first is the phylum `bryozoa` in `zoocamnet` and `zooscan` (`cyphonaute`, rows
    202 and 203). Are the genera known for the Tara Pacific images, or should the three rows go back
    to `bryozoa` and `achelata`?
  - Seven reviewed rows that name a larval stage keep the qualifier `full_body` they had before the
    curation: `calyptopsis` in `zooscan` (row 676) and in the HSN and Manta deposits (rows 2117 and
    2276), `cypris` in `zooscan` (row 1353), `cypris<Cirripedia` in the HSN and Manta deposits (rows
    2121 and 2281) and `phyllosoma` (row 2115). Other larval rows are `larvae`, among them
    `jedioceans/LClass_Ba.22.Cypris_larva` (row 1355), the three trochophore rows (55, 604 and 1886;
    the curation set row 604 from `full_body` to `larvae`) and both `actinula` rows (KI-31). Should
    the seven be `larvae`? The two `trochozoa` rows of the Bongo and DeckNet deposits (rows 1878 and
    2011) went the other way, from `larvae` to `full_body`, and are the kingdom `animalia`: is that
    folder meant as the clade rather than its larva?
  - `tara_pacific_bongo/Odontella sp.` (row 1819) is `odontella_sp.`, with no lineage, while the
    other `odontella` rows sit under the family `triceratiaceae` (KI-29). Its `ecotaxa_ID`, 62348,
    is the id the class map records for the folder, a node EcoTaxa hangs under the springtail genus
    *Odontella* (KI-29). Is the blank lineage meant, or is the row the diatom `odontella`?
  - The genus `tripos` holds 56 rows, 55 of them species, those whose source label says
    *Neoceratium* included. 11 rows are the genus `neoceratium`: the folders named `Neoceratium` in
    seven datasets, `part_Neoceratium`, two `planktoscope` mixes, and the species folder
    `Neoceratium praeolongum`, labelled at the genus. Both genera are accepted in WoRMS in the
    snapshot. In the snapshot of 2026-12-12, NCBI's record of *Tripos* (2126447) lists Neoceratium
    among its other names, which the snapshot of 2026-08-29 did not. Is the split meant, or should
    the 11 rows join `tripos`?
  - `Heterocapsa_triquetra` (`syke_ifcb_2022` row 783, `whoi` row 822, `daplankton` row 1737) and
    `daplankton/Kryptoperidium_foliaceum` (row 1740) are all `kryptoperidinium triquetrum`: two
    source classes now publish one taxon. In the snapshot of 2026-08-29, WoRMS listed *Heterocapsa
    triquetra* (110153) as unaccepted and *Kryptoperidinium foliaceum* (110154) as a junior
    subjective synonym, both with the valid name *Kryptoperidinium triquetrum* (1346683). Are
    DAPlankton's two source classes meant to be one class?
  - `daplankton/Peridiniella_catenata` (row 1749) is `full_body`, while the `syke_ifcb_2022` row it
    copies, `Peridiniella_catenata_chain` (row 1059), is now `chain`, and
    `Peridiniella_catenata_single` (row 1060) is `full_body` (pinned in
    `tests/test_daplankton_taxonomy_coverage.py`). Which qualifier is meant for the DAPlankton
    class, whose name has neither suffix?
  - The rows of the resolved KI-13 lost identifiers and got none in their place: row 602 its
    Wikidata, NCBI and BOLD ids, rows 1175, 231 and 983 their NCBI and BOLD ids, rows 813, 738 and
    1281 their Wikidata, BOLD and EcoTaxa ids, and row 1366 its BOLD and EcoTaxa ids. Are the blanks
    final, or should each taxon get identifiers of its own?
  - `lensless/ACTINOSPHAERIUM NUCLEOFILUM` (row 24) lost aphia 590589, the family Actinophryidae in
    the snapshot of the time, and BOLD 99195, and has no aphia id now; its `Family` changed at the
    same time, from `actinosphaeriidae` to `actinophryidae`. Is the row meant to stay without an
    AphiaID?
  - Of the 205 distinct pairs of a label and a `BOLD_ID`, 67 are not claimed by the row's Wikidata
    item in the snapshot; no other register in it confirms a BOLD id. Should those 67 be checked,
    kept or blanked?

**Exit condition.** Each item closes when the taxonomists answer it. The answer changes the table,
the pin or waiver named with the item, and this entry, in one change.

**Frozen-output risk: data-side.** An answer changes the published values of the rows it touches
at the next re-sync (KI-33).

---

## KI-38 — Fairdata moved its Download API and asks for a solved challenge; the resolver follows

**Where:** `resolve_fairdata_download_url`, `solve_fairdata_challenge`, `_find_ready_package` and
`probe_fairdata_package` in `planktonzilla/dataset_import/dataset_importer.py`;
`configs/dataset_import/sykezooscan2024.yaml` and `daplankton.yaml`. Output rows are **unchanged**:
the same packages, checked by sha256.

**Change (2026-12-13).** A pre-flight that day (`check_downloads=all`) stopped on both Fairdata
sources with `https://etsin.fairdata.fi/api/download/requests returned HTTP 403`. Two things had
changed upstream, and the 403 came from the second:

- The Download API moved to `/api/v3/download`. The old routes answer 404 to every path.
- Fairdata's front end answers requests' default User-Agent with 403, on the old routes and the
  new. The probe sent that default, and so did the resolver. A custom User-Agent is served.

The API also wants, on each request that changes something (asking for a package, authorizing its
download), what Etsin's own page sends: one cookie session across `etsin.fairdata.fi` and
`metax.fairdata.fi`, Etsin's and Metax's CSRF tokens, a `Referer` on the Etsin site, and a solved
proof-of-work challenge (Etsin feature flag `DOWNLOAD_CHALLENGES`). Metax issues the challenge
(`POST /v3/download/challenges/create`) and refuses a session younger than a few seconds with
`403 "Session too new"` and a `Retry-After`. A challenge is single-use. Solving it means finding a
counter for which PBKDF2 of nonce‖counter (SHA-256, 2,500 iterations that day) begins with a given
prefix: about 256 tries, a fraction of a second.

The resolver now does all of this itself, so no manual download is needed. `solve_fairdata_challenge`
is a port of the solver in Etsin's front-end bundle; the tests check it against reference solutions
computed with Node's WebCrypto. It refuses a challenge so costly that one try could outrun its time
limit, a ceiling the page does not have. The resolver's requests honour `Retry-After` as the page
does: three attempts in all, each wait 1.5 times the last, and no wait over two minutes. A POST
retried that way is a new attempt, with Etsin's token read again and a new challenge solved, because
the one it carried may already be spent. Every request carries the importer's `http_user_agent`, the
probe's included.

The probe (`check_downloads`) runs the three GETs of the flow: app config, Metax session and package
status. It honours `Retry-After` the same way. It never sends the POSTs, so it cannot show that a
challenge will be solvable or an authorization granted. `_fetch_single_use` downloads the
single-use link once and does not retry.

**A second bug, found on the way.** `_find_ready_package` searched the response's `partial` list,
which holds packages of *subsets* of a dataset, before the whole-dataset package. Since its
generation on 2026-10-12, sykezooscan2024's response has listed a ready partial package holding one
file of the deposit, so the resolver would have authorized that file instead of the whole package.
The function now accepts only a package whose scope is the whole dataset. Here the subset happens to
be the inner archive without the readme, so the images would probably have come out the same. For a
deposit of several files the result would have been a silent subset.

**Unchanged:** the parameter is still `cr_id`, `authorize` still returns a ready single-use URL, and
`_fetch_single_use` still downloads it exactly once.

**To watch:** Etsin has a newer download service behind a flag (`DOWNLOAD_SERVICE_V3`, off on
2026-12-13). If it is switched on, expect the flow to move again. The resolver then stops with the
manual fallback, and the pre-flight reports the failure before a build starts.

*Verified 2026-12-13 against the live services, from a client sending a neutral User-Agent:*

- *The probe reported both packages ready (79.4 MB and 2.7 GB).*
- *The resolver, with its first package lookup forced to miss, ran app config, session, status, a
  challenge (refused as too new, retried after the 4 s it asked), `POST /requests`, a second
  challenge and `POST /authorize`, and returned a URL.*
- *`pz_import_dataset action=import dataset_import=sykezooscan2024` downloaded the 79,363,785-byte
  package, whose sha256 matched the API's, and built 20 classes / 22,753 images.*
- *daplankton's authorization returned a link whose `HEAD` answers 200 for `…_vvb4w3j9.zip`.*

*The project's own User-Agent went out from that client only on three read-only GETs (app config,
Metax session, and a package-status lookup for a test id), and Fairdata answered all three normally:
200, 200, and a 404 for the unknown id, not the 403 of a refused client. Everything else above used a
neutral User-Agent of the same shape (a name, a version and a `+https://` contact URL), which was
served normally.*

**Frozen-output risk: none.** The same packages, checked by sha256.

---

## KI-39 — a build takes every source's raw files from the Hub backup, pinned by checksum to one commit

**Where:** `planktonzilla/dataset_import/source_backup.py` (the pins, the verified fetch, the probe,
the shard reader) and `raw_backup_pins.json` beside it; `fetch_uris`, `fetch_from_backup`,
`download_targets` and `probe_downloads` of `DatasetImporter` in
`planktonzilla/dataset_import/dataset_importer.py`, and the importers that obtain a file some other
way (`PlanktonSet1DatasetImporter`, `FairdataPackagedDatasetImporter`,
`GlobalUVP5NetDatasetImporter`, `frepj_importer.py`, `tara_pacific_importer.py`); `raw_files_from`,
`backup_pins` and `backup_source` in `configs/dataset_import/default.yaml`, the command-line
`raw_files_from` in `configs/generate_planktonzilla.yaml` and `configs/import_dataset.yaml`;
`update_pins` and `pins_path` in `configs/backup_sources.yaml`. Output rows are **unchanged**: the backup holds the files the
publishers served, and a file is used only when its sha256 is the pinned one.

**Change (2026-12-20).** A build downloaded each source from its publisher, so it needed every
publisher to answer on the day it ran. KI-30 (NCEI) and KI-38 (Fairdata) each record a day one did
not. `pz_backup_sources` already copied every source, unmodified, into one Hub repo,
`mofomo/raw-plankton-datasets` (KI-30), but no build read that copy: the one reader foreseen was
`planktonset1.0`, through an `archive_mirrors` entry that was never committed.

Every importer now reads its raw files from that backup first. Three things decide what it reads:

- **The pins** (`raw_backup_pins.json`, committed with the package): the repo, **one commit** of it,
  and for each source every file's path, size, sha256, origin and route. An importer names its
  folder of the backup with `backup_source`, and reads each file at the pinned commit. A file is
  used only when its size and sha256 are the pinned ones, on arrival and again before a copy on disk
  is reused. The branch of the backup is never followed, so a later backup run changes no build
  until the pins are refreshed and committed.
- **`raw_files_from`**, per source and, bare on the command line, for a whole `pz_planktonzilla`
  run (where it wins over the registry's `extra_overrides` and over `import_overrides`) or for the
  one source of a `pz_import_dataset`:
  - `backup` (the default): the pinned copy; a file the backup cannot serve is taken from its
    publisher, after a warning that says why.
  - `backup_only`: the pinned copy or an error that names the file, the reason and the two other
    values. No importer sends a request to a publisher.
  - `origin`: the publisher only, as if the backup did not exist. The pins are not read.
- **The gate on the repo.** The backup is public and **gated**: the Hub serves its files only to an
  account that was granted access, through its token (`HF_TOKEN`, or the login `hf auth login`
  saved; `HF_TOKEN` takes precedence).

Why a gated copy on the Hub and not the publishers: the bytes are fixed, so two builds read the same
inputs whatever a publisher serves that day, and one host has to answer instead of every
publisher's. Why the publishers stay as the fallback: this repository is public, and anyone outside
the project has no access to the backup. For them the default must keep working, and it does.

Consequences, stated plainly:

- **The fallback is per file, loud once, and not a failure.** Without access the first file is
  refused, a warning says so and how to request access, and that file comes from its publisher. The
  refusal is remembered for 15 minutes (5 for a Hub that did not answer), process-wide, so a source
  of nine files costs one refused request and the rest report at `INFO`. A build that started
  without access picks the backup up once access is granted.
- **The token is cleaned as the Hub client cleans its own, and is not quoted.** `huggingface_hub`
  removes line ends and the blanks around a token it finds itself (`HF_TOKEN`, the saved login), and
  sends one it is handed as it came. The backup route hands it the importer's `hf_token`, which
  defaults to `HF_TOKEN`, so a `HF_TOKEN` read from a file that ends in a newline worked for the
  client and was, here, a header the HTTP layer refused in an error that quoted it. The route now
  cleans the token first, and the outage memory takes the two spellings of one token for one
  account. What the route says of a failure is scrubbed of the tokens in use, of whatever looks like
  a Hub token or follows `Bearer`, and of the query string of a signed address, and the client's
  error is chained to it only where it quotes neither. A token that still holds a character no
  header may (a NUL, a form feed) is a refusal, `the token in use cannot be sent as an HTTP header:
  check HF_TOKEN, or hf_token, for stray characters`, without the client's words. The same fault
  predated the route wherever a run hands its token to the client, and those places now clean and
  scrub it the same way: the build's push, its version tag and the pre-flight's checks of `base`
  and of the push target, the pushes of `pz_generate_planktonzilla`, `pz_update_planktonzilla` and
  an importer, `pz_backup_sources`, and the FREPJ publishing helper. An error of theirs that would
  end the run quoting a credential is replaced by one that says what failed without it, and whose
  traceback prints nothing of the original. The configuration tree that `pz_import_dataset` and
  `pz_train` print and save to `config_tree.log` shows a key that is `token` or ends in `_token` as
  `<set, not shown>`, or `null`. The limit: the HTTP layer refuses that header inside `httpcore2`,
  the HTTP core of the pinned `huggingface_hub`, whose logger quotes it at `DEBUG` before any of
  this code sees the error. No entry point sets that level unless asked to (`hydra.verbose=true`
  does), and a token typed on a command line is still saved in clear in Hydra's `.hydra/` files.
- **The deprecated `pz_generate_planktonzilla` reads the backup as `pz_planktonzilla` does.** It
  hands the run's `hf_token` to every importer it builds, unless a source's overrides name a token
  of their own, so the account that pushes is the one that reads the gated backup. The token is set
  on the built importer and never written into an override block, because those are logged. A
  `raw_files_from` other than `backup`, `backup_only`, `origin` or null is refused before anything
  is built, with the message `pz_planktonzilla` gives.
- **`+dataset_import.<key>=…` is refused on the command line of a build.** No build command has a
  `dataset_import` node: each source's importer is composed from that source's own overrides. Hydra
  refuses `dataset_import.raw_files_from=origin` on the command line of `pz_planktonzilla` and
  suggests `+dataset_import.raw_files_from=origin`, which composed without a word and was read by
  nothing: the run went on along the backup route for a user who believed only the publishers were
  read. Both build commands now refuse such a node before anything is built, naming its keys (not
  their values, one of which may be a token) and the two spellings a run reads: the bare
  `raw_files_from=<route>`, and `dataset_import.<key>=<value>` inside `import_overrides` or inside a
  registry entry's `extra_overrides`. `pz_backup_sources`, which builds its importers the same way,
  refuses such a node too. Its route is always `origin`, so its message says there is no route to
  choose, names those two places, and names the run's `hf_token` as the account it reads and writes
  the Hub with.
- **A fallback can build something else than the backup would.** What a publisher serves during a
  fallback is compared with the pin, and a difference is a warning, never a refusal: the publisher
  is entitled to a new version, and the user hears of it. NCEI's archive and Fairdata's packages are
  not compared, because both are built on request and no two downloads are the same bytes.
  `backup_only` is the mode for a build that must not depend on this.
- **`refresh=redownload` does not fetch a pinned file again.** A copy on disk is hashed before every
  reuse, so it is the file a new download would give; fetching the registry's 119 GB again could
  only bring the same bytes. The flag keeps its meaning for what a publisher serves, and the
  imagefolder is still removed and rebuilt. Moving a build to newer files is a pins refresh, not a
  refresh of the build.
- **The pre-flight follows the route.** `dry_run=true check_downloads=all` now checks each pinned
  file in the backup (one metadata request: its size at the pinned commit, and its sha256 where the
  Hub discloses one, for a file stored in LFS; a fetch checks the sha256 of every file) and asks a
  publisher only where the backup cannot serve. It is no longer the audit of the publishers; that
  is the same command with `raw_files_from=origin`. When the backup as a whole is out of reach the
  report says so once, as a warning named `backup`, and probes the publishers the run would use.
- **The backup costs the account its download allowance.** A full default build reads about 119 GB
  from the Hub, and an interrupted file is fetched again from the start. When the allowance is used
  up the Hub refuses, and the default mode goes to the publishers like any other refusal.
- **The copies on disk and the pinned paths are checked, not trusted.** Each file is kept in a
  directory named after the first 16 characters of its sha256, under `…/backup/`. One that is a
  symbolic link is never emptied: a pinned copy found through it is reused, but when its file has to
  be fetched, the link is removed, with a warning, and the file is fetched into a directory of its
  own, so that emptying a directory for a new download never reaches what a link points at. Copies
  kept on another disk go through a link or a mount point at `…/backup/` or above. A pinned path is
  read as the Hub client reads it, segment by segment as Windows would, so pins that name a drive
  (`c:archive.zip`) are refused when they are read: the client would refuse every download of that
  file before asking the Hub anything. A colon elsewhere in a name is accepted.
- **Three things do not come from the backup.** `lensless` is the copy bundled in this repository.
  A hand-downloaded archive shadows the backup as it shadows the URLs. And the importers still
  request metadata (EcoTaxa, WHOI's IFCB dashboard, published tables) after the import:
  `raw_files_from` governs raw files, so a `backup_only` build still talks to those services, and
  a request that fails stops it.
- **What the Tara Pacific sources gain (KI-29).** Their manifests are pinned files, and their
  vignettes are read out of the backup's tar shards (10 shards, 14.2 GB) in one pass each, instead
  of one EcoTaxa vault request per vignette, 2.35 million of them. A shard is worth waiting for, so
  an unreachable Hub is asked again after its 5-minute cool-down, up to `max_download_retries`
  tries: at the default, 20 minutes for each shard, and the shards of a source are asked for one
  after the other (100 minutes for the 5 of `tara_pacific_decknet`). Each wait is a warning that
  names `raw_files_from=origin` as the way to skip it. A shard that is given up sends its vignettes
  to the vault after one warning that counts them; under `backup_only` the first one stops the run.
  And the objects are those of the pinned manifests, not of whatever EcoTaxa lists on the day.
- **Offline mode and a token that cannot be sent are not waited for.** A shard's patient tries wait
  for a Hub that did not answer, because a wait can end that. The Hub client reads its offline mode
  (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`) once, when it is imported, so no wait inside the
  process ends it: that failure is filed as an unreachable Hub flagged lasting, also in the outage
  memory, and a shard meeting it is given up at once, with a reason that names the variable to
  unset. A token the HTTP layer will not send is a fault of the credential, and the Hub was asked
  nothing: it is filed as a refusal, remembered for 15 minutes like one, and not waited on either.
- **An imagefolder built from an EcoTaxa-paged manifest keeps that manifest.** The vignettes were
  placed by it, completeness is counted against it and the metadata step reads its rows, so replacing it
  under a built imagefolder would strand objects. It is kept with one warning per manifest in each
  run, and the backup is not asked. The source moves to the pinned manifest and the shards when its
  imagefolder is deleted, which `refresh=redownload` does. `pz_backup_sources refresh=redownload`
  deletes it too, with a warning, when a manifest it pages again is not the one it found: the
  manifests it pages are the build's own.
- **A forced download removes the imagefolder before it replaces the manifest.** `pz_planktonzilla
  refresh=redownload` removes a source's imagefolder at that source's turn, but it settles the
  manifests of every selected source before the first import. A run that stopped in between left a
  new manifest under an old imagefolder, which the next run, judging it complete by its count,
  joined to rows that were not its own, with nothing to show for it. With a backup in use the
  importer now removes the imagefolder itself, with a warning, just before a manifest it was laid
  out from is replaced, by the pinned copy or by a manifest EcoTaxa pages again that differs from
  it: a run that stops in between leaves the old manifest without an imagefolder, which the next run
  builds. A manifest installed where there was none, under an imagefolder that holds vignettes, is
  said to be taken for the one they were laid out from, and nothing is removed. Under
  `raw_files_from=origin` the manifest is paged over the old one as before this change, so an
  interrupted `refresh=redownload` there can still leave a manifest paged again under the old
  imagefolder.
- **The kept-manifest warning is given once per run.** `pz_planktonzilla` settles the manifests
  before the first import and again at the source's turn, so the seven manifests of the four sources
  gave fourteen warnings for seven things to say. A manifest that is kept is now a warning the first
  time an importer says so, and one line at `INFO` after that. The warning is given before the
  backup is asked anything, so it cannot know whether the account is let in, and it is written for
  both: it names the command that rebuilds that one source (`pz_planktonzilla base=local
  'sources=[<source>]' refresh=redownload`), says what the same command does for an account without
  access (every vignette from the vault again, or, under `backup_only`, an error), and tells nobody
  to delete an imagefolder.
- **`pz_import_dataset` obtains the Tara Pacific manifests itself.** Only `pz_planktonzilla` fetched
  them, before the first import, and `pz_import_dataset` runs the import alone: on a fresh
  `data_dir` it failed with a `FileNotFoundError` for a manifest nothing had asked for. The import
  now obtains them before it lays out the vignettes. With a backup in use it settles every manifest
  against its pin, once per importer, by the rule above. Without one it pages only a manifest that
  is missing, so an import with its manifests on disk asks and writes what it always did.
- **`planktonset1.0` has three routes** (backup, `archive_mirrors`, NCEI), and an `archive_mirrors`
  entry can no longer point at the backup: see the 2026-12-20 update of KI-30.
- **What the backup tool must never do: copy the backup from itself.** On the default route an
  importer names the backup's own files as its targets. `pz_backup_sources` therefore builds every
  importer with `raw_files_from=origin` whatever the configuration says, refuses a run given another
  value, and refuses a source whose importer lists a file of the backup: skipping such a file would
  stage the source without it, and the upload deletes from the Hub what a run did not stage. For the
  same reason an importer keeps what it took from the backup under `raw_dir/backup/`, apart from the
  publisher downloads that `pz_backup_sources` reuses. An archive a default build fetched is thus
  never mistaken for a publisher's copy, and the tool asks the publisher again.
- **The pins follow the backup by hand, behind guards.** After a run that pushed without a failed
  source, `pz_backup_sources` says whether the committed pins still describe the repo, and
  `update_pins=true` rewrites them from the manifest it uploaded and the commit that followed. It
  refuses on a dry run or with `push_to_hub=false` (no commit to pin), after a failed source (the
  commit may hold that source's files replaced while the manifest keeps its old record), when no
  pins can be derived from the manifest (a record that does not list its files) or the pins file
  cannot be opened, when the repo's tree at that commit is not what the manifest describes, and,
  for the packaged file, when the pins would name another repo, drop a source they describe or keep
  one without any of its files (`pins_path` lifts the last three). The tree is checked from one
  listing of the commit; a file the listing gives no sha256 for (one kept in plain git, outside LFS)
  is downloaded at that commit and hashed unless the staged copy vouches for it, and a download that
  fails refuses the write too. Pins without a source stop its import at construction, so these are
  refusals and not warnings. What the new pins change for a build is something else: the Hub is not
  the publishers, and whether to commit is the reader's call. So it is said before the write, at
  `WARNING`, source by source and file by file, with the sources this run backed up itself told
  from those whose record it took from the Hub.
- **The backup tool stops before it uploads what it cannot vouch for.** A run merges its sources
  into the `manifest.json` the Hub holds, read at the head commit, so one that is there and is not a
  JSON object, or whose `sources` is not one, stops the run: read as an empty one, it would upload a
  manifest of this run's sources alone. A source whose importer names no file to copy fails
  (`no file to back up`): synced, the empty list would delete its folder on the Hub. A `pins_path`
  that is a directory is refused before the run starts. And the refresh command the report prints
  names `repo_id=<repo>` for a repo other than `mofomo/raw-plankton-datasets`, since pins refreshed
  against the default repo would describe another backup.
- **A copy supplied by hand is preserved, not served.** A source backed up while a hand-downloaded
  archive shadows its download is recorded with that archive, by the route `manual`. A build finds
  a file of the backup by the address its publisher serves it at, and such a copy has none: pins
  derived from that state name the source and serve nothing of it, so a default build downloads
  from the publisher and `backup_only` refuses the source. Every comparison of the pins warns of
  it, with the files a refresh would give up. It is a warning and not a refusal because no build
  stops, and because the day a publisher's own file can no longer be had, the copy made by hand is
  the only one left to keep (`scripts/mirror_planktonset1.py` exists for that day, KI-30).
- **A new source builds from its publisher until it is pinned.** `backup_source` is `null` by
  default; a source gets it once a backup run holds its files and the refreshed pins are committed.
  The same holds for one file: an import says at `INFO` that a file is not in the pins and is taken
  from the publisher, and under `backup_only` that is an error.

**Unchanged:** how an imagefolder is laid out from the raw files, the class-tree and md5 checks that
gate `planktonset1.0` and FREPJ's tables whichever route served them, the Fairdata flow of KI-38
when the backup cannot serve a package, and the rows a build emits.

**Frozen-output risk: none.** The same raw files, checked by sha256; the published dataset and the
released models are not touched.

*Verified 2026-12-20 against the real backup at the pinned commit, which was the head of the repo's
`main` that day, with a granted account's token and `push_to_hub=false`. Each check ran on this
change as it then stood, before its review fixes, unless it names `28a2bda`, the code after them.
The later change to how the token is cleaned and kept out of messages (in the consequences above)
was checked only against a Hub on 127.0.0.1, with made-up tokens:*

- *Every file the pins list outside the bundled `lensless` copy, 45 files / 118.7 GB, was fetched
  through its importer under `raw_files_from=backup_only` and matched its pinned size and sha256.*
- *17 sources were built from the backup only, and each imagefolder was compared (every file's path
  and the sha256 of its bytes) with one built by the code before this change: from the publisher
  itself for 11 of them (`daplankton`, `flowcamnet`, `frepj`, `isiisnet`, `medplanktonset`,
  `planktoscope`, `syke_ifcb_2022`, `sykezooscan2024`, `uvp6net`, `zoocamnet`, `zoolake`); from the
  pinned archive handed over as a hand-downloaded file for `planktonset1.0` (NCEI builds its archive
  on request, so no two downloads compare) and for `zooscan` (SEANOE's download could not be read to
  the end that day); and, for the four Tara Pacific sources, from the one-request-per-vignette
  pipeline with the vault's answers read out of the shards. All 17 are identical: 7,065,586 images,
  32.9 GB.*
- *`whoi` was built for two of its nine years (470,173 images), identical to the earlier code's
  build over the same two archives. Its other seven years, `jedioceans` and `global_uvp5` were
  fetched and verified but not built: the verifying machine had no disk for them.*
- *Full `pz_planktonzilla` runs (import, redefine, assemble, save) saved the same rows on the
  default route as the code before this change did from the publishers, by one sha256 over every
  column and every image's bytes: 24,342 rows of `lensless` and `zoolake`, and 113,028 once `frepj`
  was added (the default-route side of that one assembled the imagefolders of the run below). With
  `tara_pacific_manta` as well, the default route saved 248,904 rows, took every raw file it
  downloaded from the backup, and built four imagefolders identical to their references; on
  `28a2bda`, it saved the same rows again, to the same sha256.*
- *On `28a2bda`, `pz_import_dataset` built `tara_pacific_manta` on an empty `data_dir`, its
  manifests and its vignette shard taken from the backup (135,876 images, identical to the
  reference), and built `zoolake` under `backup_only` with a trailing newline in `HF_TOKEN`. No log
  and no saved config tree held the token; the tree shows `hf_token: <set, not shown>`. With
  `HF_HUB_OFFLINE=1`, `backup_only` stopped after 10 s, without waiting, and said that the client
  was in offline mode.*
- *On `28a2bda`, the pre-flight (`dry_run=true check_downloads=all`) sent 45 requests, all to
  the backup at the pinned commit, and reported no blocking failure, with or without a trailing
  newline in `HF_TOKEN`. With `raw_files_from=origin` nothing was asked of the Hub, and its report
  was, line for line, that of the code before this change, but for NCEI, which answered one run and
  dropped the other: that changed NCEI's lines and the totals. Run twice more over `planktonset1.0`
  alone, NCEI dropped the old code's probe once more, then answered both runs, and those two reports
  were the same.*
- *Without a token, the default pre-flight gave one `backup` warning, was refused the 8 requests
  already in flight and sent the Hub no other, then probed the publishers; `backup_only` reported 20
  blocking failures, each naming the gated repo. In an earlier `backup_only` run without a token,
  the Hub answered one of the 8 requests with 429; it was asked once more, and answered 401.*

---

## KI-40 — `global_uvp5` depths are 1.2 m deeper in the deposit than in the published dataset

**Where:** `metadata_sources/files.py`, `GlobalUVP5Metadata`: `Depth_min` / `Depth_max` are the
`depth` column of `objects.tsv.gz` (SEANOE 107583).

**Today:** the published `planktonzilla-17M` took its depths from EcoTaxa. Over 20,000 of its
UVP5 rows matched by `ObjID` (2026-12-29), the 13,428 that have a depth are all exactly 1.2 m
shallower than the deposit's. The deposit is consistent with its own 5 m depth bins, and nothing
read here says why the two differ.

**Decided (2026-12-29):** keep the deposit's depths. A build copies what the deposit records and
applies no correction. A dataset that mixes
published and rebuilt UVP5 rows has a 1.2 m step between them: keep one convention for the
whole source (a `global_uvp5` rebuild replaces all of its rows, so splicing does not mix them).

---

## Source-license transcription (KI-14 – KI-15)

The `license` / `license_url` columns are transcribed verbatim from the `license:` field of
each `configs/dataset_import/*.yaml` into `constants.DATASET_LICENSES`, and
`tests/test_dataset_licenses.py` fails if the two ever disagree. Faithfulness to the importer
configs is the guarantee; whether each *config* states the right thing is a separate question,
and for two of the fifteen sources it is genuinely open. Both are recorded as stated and
carry a `license_url` pointing at the authoritative source record so a consumer can check
the real terms rather than act on a slug that does not carry them.

## KI-41 — the backup repo was renamed, and its old name no longer redirects

The backup moved from `mofomo/raw-plankton-datasets` to `project-oceania/raw-plankton-datasets`,
and the old name redirected. On 2026-12-29 `pz_backup_sources`, still naming the old repo, called
`create_repo(exist_ok=True)`, which follows no redirect: an empty public repo was created at the old
name. While it exists, a checkout whose pins name `mofomo/` finds none of the pinned files there, so
it downloads from the publishers, and stops under `raw_files_from=backup_only`. The pins,
`configs/backup_sources.yaml` and the documentation now name `project-oceania/`, and `ensure_repo`
refuses a name that answers as another repo. Deleting the empty repo is left to its owner. Entries
above that name `mofomo/` mean the repo now at `project-oceania/`.

## KI-42 — `Temperature` became `water_temperature` and `Humidity` left the columns: the schema differs from the published dataset

**The published `planktonzilla-17M`** has the columns `Temperature` and `Humidity`, filled for `whoi` alone
from each IFCB sample bin's `.hdr`: readings the instrument records about itself (temperatures from
−65.5 to 94.6), not of the water or the place. The published dataset is unchanged.

**A build** has `water_temperature` instead, which holds water temperature only (for `whoi`, the MVCO
daily value of the sampling day), and no `Humidity`. The instrument's readings are
`custom_metadata.instrument_temperature` (with `instrument_temperature_source`) and
`custom_metadata.instrument_humidity`.

**No source value is altered or dropped.** A record keeps what the source wrote;
`dataset_import.metadata.normalise_record` only leaves out what was not recorded (None, blank, NaN).
Placeholders (99999, 999, 12:00:00, ...), out-of-range readings, single coordinates, pixel sizes in the
source's unit and key, and recorded wall times are all kept. No time zone is converted or added: an offset
is written only where the source or its documentation states the zone, and
`custom_metadata.timestamp_timezone` is `"not stated"` for a time without one (`"assumed UTC"` where the
time was read from a file name whose convention states no zone). `metadata_version` is 3, so cached tables
are extracted again.

**Cases that need saying.** The Tara Pacific environmental table writes `nav`, `npr` or `nap` for "no
value": the next method is read, and where none gives anything else the code is what is recorded
(`water_temperature` is then null and quoted, `salinity` and the other keys hold the code, flagged). Its
`net_mesh` and `net_mesh_um` share `net_mesh_um`; where both are given and differ, `net_mesh` keeps its own
key. **FREPJ positions are derived:** a site's position is the centroid of its `Table_S1` rows that have both
axes as numbers, and a site whose rows are more than 10 km apart has none; neither a row left out nor a
withheld position is said in `validation_issues`.

**`validation_issues`** (every row; a JSON list of messages, `[]` when none, never null) says what is wrong:
non-numeric text (the float column is then null and the message quotes the text); positions out of range,
half recorded or 0/0; depth placeholders, negative depths, `Depth_min` above `Depth_max`;
`water_temperature` outside [−2, 40], `instrument_temperature` outside [−50, 100], humidity outside
[0, 100], salinity outside [0, 42]; a `timestamp` that is not ISO 8601, is before 1990 or in the future, or
disagrees with the date in the file name; placeholders and wrongly encoded text of particular sources.
An unstated time zone is not an issue. The checks are in `planktonzilla_dataset/validation.py`, and each
build logs the number of flagged rows per source.

**A base that has `Temperature` or `Humidity`** is migrated when it is loaded
(`make_planktonzilla.migrate_base_metadata`, also run by `pz_update_planktonzilla`): `Temperature` is
renamed, and so are the `temperature_source` and `temperature_time_offset_s` keys of the other sources; for
`whoi` rows the old value moves to `custom_metadata.instrument_temperature` and `water_temperature` comes
from `custom_metadata.water_temperature`, else null; `Humidity` moves to
`custom_metadata.instrument_humidity`. The carried rows are then validated like built ones. The published
base has no `custom_metadata`, so **splicing into it leaves `water_temperature` null for every carried
`whoi` row**; rebuild `whoi` to fill it. Rows carried from a base built before this change keep what that
build wrote, including values it had converted or left out, until their source is rebuilt: **only a build
from scratch holds the values as recorded.** Publish the result on a `push_revision`.

Paper code (`planktonzilla/paper`) reads both schemas; the statements it and
`docs/REPRODUCING_THE_PAPER.md` make about `Temperature` and `Humidity` are about the published dataset.

**`custom_metadata` keys renamed to one name:** `station`/`sampling_station` → `stationid`;
`net_type`/`samplinggear` → `sampling_gear`;
`temperature_time_offset_s` → `water_temperature_time_offset_s`; and the names the Tara Pacific code
already gave the same EcoTaxa columns: `tot_vol` → `total_volume`, `tot_vol_qc` → `total_volume_qc`,
`net_mesh` → `net_mesh_um`, `net_surf` → `net_surface`, `tow_nb` → `tow_number`, `duration` →
`net_duration`, `barcode` → `sample_barcode`; FlowCam `serialno` → `instrument_serial_number`.
`ecotaxa_project` is an integer everywhere.

**Pixel sizes keep their source's key and unit:** `particle_pixel_size_mm` (ZooScan, mm), `pixel_size`
(UVP5, mm), `pixel` (UVP6, mm or µm as recorded), `pixel_size_um` (µm).

**Left apart, because nothing shows they are the same quantity or unit:** `cruise` / `cruise_name`;
`sampling_project` / `program`; `min_mesh`, `max_mesh` / `minimum_mesh`, `maximum_mesh` /
`sieve_min_um`, `sieve_max_um`; `imaged_volume` / `fluid_volume_imaged` / `volimage` / `ml_analyzed`;
`net_surface` / `net_surface_m2` / `gear_net_opening`; `instrument_id` / `instrument_serial_number`;
`celltype` / `flow_cell_type`; FREPJ's `site`, `site_name` / `stationid`; MedPlanktonSet's
`sampling_depth` ("surface", no number). The unit of `total_volume` is not verified to be the same in
PlanktoScope as in the net-sampled sources.

## KI-14 — `whoi` is recorded as `mit`, the license of a *code* repository

**Where:** `configs/dataset_import/whoi-plankton.yaml` (`license: "mit"`,
`source_url: https://github.com/hsosik/WHOI-Plankton`); 3,563,595 images, **20.5% of the
corpus** — the second-largest source.

**Today:** MIT is a software license, and the `source_url` it was taken from is a GitHub
repository. The repository's terms need not be the terms of the IFCB imagery hosted at
`ifcb-data.whoi.edu` and listed by `WHOIMetadata`. `license_url` therefore points
at the repository rather than at a license deed.

**Risk: downstream-legal.** A fifth of the corpus is currently advertised as MIT — the most
permissive value in the table — on the strength of a code license. Confirm upstream before
anyone relies on it for redistribution. Correcting the slug changes a published column.

**The Hub LICENSE.md does not settle this (2026-08-04).** KI-24 established that LICENSE.md is
the authority over this repository, and that on comparison "fourteen of fifteen agreed" with
only `zoolake` differing. `whoi` is one of the fourteen — so the published notice states `mit`
too. That is agreement, not corroboration: both sides were transcribed from the same GitHub
repository, so the authority carries the same unverified inference. **KI-14 is not closed by
KI-24, and the escalation still points upstream** — to the IFCB imagery terms at
`ifcb-data.whoi.edu`, not to a document that inherited the slug. It is the single largest open
question in this file by affected rows (3,563,595).

## KI-15 — `planktonset1.0` is recorded as `other`, which states nothing

**Where:** `configs/dataset_import/planktonset1.yaml` (`license: other`); 60,736 images, 0.35%.

**Today:** `other` is the HuggingFace placeholder for "not one of the known slugs" and gives a
consumer no terms at all. `license_url` therefore points at the NOAA NCEI DOI for accession
0127422 (`https://doi.org/10.7289/v5d21vjd`, already recorded in the config's citation), which
is the authoritative record for the actual terms.

**Risk: downstream-legal, bounded.** The smallest ambiguity in the table, but it is the one
value a license filter cannot act on: `other` can be neither included nor excluded on merit.

---

---

## Verified non-issues (checked and dismissed — do not re-open)

The audit tested and *rejected* these as legitimate conventions, not defects:

- `living` ⇔ `root_class == 'living'`: **0 mismatches** — 2,020/2,020 living rows of the 2,358
  on 2026-12-12 (1,276/1,276 of the 1,485 base rows when this was recorded).
- **0** conflicting source mappings (a `(Dataset, Raw_Labels)` pair never maps two ways);
  *(still true, and a different axis from **KI-31**, which is one `Raw_Labels` mapping two ways
  across DIFFERENT datasets — untested until 2026-09-01);*
  **0** duplicate rows.
- Each `proposed_label` has exactly **one** lineage.
- Shared **species epithets** (`socialis`, `fusus`, …) are normal — the `Species` column
  holds the epithet only, not the binomial.
- ~~`ecotaxa_ID` `;`-multi-values and the coarse external-ID crosswalks are by design.~~
  *Withdrawn 2026-12-12:* since the team's manual curation (KI-33) the column mixes the legacy
  crosswalk with EcoTaxa taxon ids, and a label can carry more than one value — open as
  **KI-35**.
- A name in two rank columns is a genus name that is also a species epithet, not rank
  contamination. On 2026-12-12 only two names are in two columns: `porpita` (the tautonym
  *Porpita porpita*) and `tripos` (the genus *Tripos* beside *Dinophysis tripos*). The other two
  homonyms recorded here before are gone: every `ctenophora` row is under the comb-jelly phylum
  (KI-29), and the `jedioceans` row that carried the millipede genus `siphonophora` is now
  `siphonophorae`, the cnidarian order.

*Recorded 2026-07-13 from the `planktonzilla_taxonomy.csv` consistency audit; re-measured on the
curated table on 2026-12-12, when one item was withdrawn, one reworded and the figures updated.
Pinned by `tests/test_taxonomy_known_issues.py`. The table in the repository is no longer frozen
and the dataset published on HuggingFace Hub still is: the team's manual curation of 2026-12-12
(KI-33) corrected KI-8, KI-9, KI-10 and KI-13 in the table, and a correction reaches the published
dataset only when a build that took its taxonomy from the table is pushed to the Hub, the step a
golden-output diff against the published HuggingFace reference (`HARDEN-01` / `HARDEN-02`) is meant
to gate. That harness does not exist yet, and any `pz_planktonzilla` run with a `base` takes the
taxonomy from the table by default (KI-33).*
