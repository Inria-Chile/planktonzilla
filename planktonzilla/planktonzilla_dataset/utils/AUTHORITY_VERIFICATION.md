# External-authority verification of `planktonzilla_taxonomy.csv`

Derived by hand from the findings of `planktonzilla/planktonzilla_dataset/utils/verify_taxonomy_ids.py`.
This document is a SNAPSHOT of what the automated cross-check reports; the authoritative, always-current
statement is the test suite `tests/test_taxonomy_authority_crosschecks.py`, which CI runs on every push to
main and every pull request targeting main.

**Rewritten on 2026-12-12, after the team's manual curation of 2026-12-12 (KI-33).** The project's
taxonomists corrected the table by hand, in a sheet that was then merged into the CSV; the three registers
were harvested again. Every number, table and figure below that describes the current state was measured
on the curated table against that new snapshot, and every number given for the state before the curation
on the previous table. Before the curation this report read 2,331 findings (59 ERROR / 718 WARN / 1,554
INFO) against the snapshot of 2026-08-29; it now reads 1,530 (18 ERROR / 205 WARN / 1,307 INFO).

## What is verified, and why it is not circular

`utils/extract_taxon_ids.py` filled `aphia_ID`, `NCBI_ID` and `BOLD_ID` by reading Wikidata claims
(P850 / P685 / P3606) off the Qcode it had matched for each taxon. No step ever asked WoRMS or NCBI
whether the identifier they were handed denotes the organism the row claims. This check does exactly
that: it resolves every identifier at its own register and compares the register's accepted name, rank
and full classification against the row's `proposed_label` and seven rank columns. Since the curation the
taxonomists also add, replace and remove identifiers by hand; the check treats a hand-entered identifier
exactly like a harvested one.

The lineage test is deliberately not a slot-for-slot comparison — WoRMS, NCBI and the CSV do not use the
same intermediate ranks. For each populated rank cell it asks *where that name sits in the register's
ancestor chain*: present at the same rank (agreement), present at a different rank (`rank_slot_drift`),
or absent from the chain entirely (`lineage_contradiction`). Only the third is evidence of a different
organism. Two bounds keep the test honest: the `Species` column holds a bare epithet, so the binomial is
the form looked up; and a chain cannot contain ranks below the identifier's own, so cells deeper than the
identifier are left to the coarseness check rather than reported as contradictions.

## Provenance

| | |
|---|---|
| snapshot generated | `2026-12-12T15:27:09+00:00` |
| taxonomy CSV | `planktonzilla_taxonomy.csv`, 2,358 rows, sha256 `a3849a72ad03d3b5…` |
| ncbi | 706/706 resolved — `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi` |
| wikidata | 786/786 resolved — `https://www.wikidata.org/w/api.php` |
| worms | 818/818 resolved — `https://www.marinespecies.org/rest/AphiaRecordByAphiaID + AphiaClassificationByAphiaID` |

## Coverage

- **1,976 of 2,358 rows (83.8%)** carry at least one identifier a register can be asked about.
- The remaining **382** carry none. Most are non-taxonomic labels (`artefact`, `detritus`,
  `bad focus`) or coarse operational classes for which no register entry exists; a blank `aphia_ID` on a
  freshwater taxon is also expected, WoRMS being a marine register (the "marine bias" caveat of
  `FREPJ_DRAFTED_IDS.md`, numbered KI-5 there; `KNOWN_ISSUES.md` uses KI-5 for something else).
  Before the curation the count was 333. Of the 382, 130 are rows marked living (74 of the 333
  before), among them 24 of the 25 rows whose label ends in `_like`.
- **2,310 distinct identifiers** were resolved (818 AphiaIDs, 706 NCBI taxids, 786 Qcodes). They sit on
  838 of the table's **945** distinct taxon assertions; the other 107 carry no identifier. An assertion
  is one combination of label, rank cells and identifiers, and since the curation every `proposed_label`
  has exactly one.
- `BOLD_ID` and `ecotaxa_ID` are **not** verified: BOLD publishes no stable by-identifier taxonomy record
  and EcoTaxa category ids are a project-level UI vocabulary, not a nomenclatural authority. Earlier
  versions of this report added that BOLD is covered indirectly through Wikidata's P3606 round-trip. It is
  not: that part of the checker has never produced a finding, because the checker loads only `aphia_ID`,
  `NCBI_ID` and `wikidata_ID` for a taxon. Replayed by hand on the committed snapshot, the round-trip
  confirms 138 of the table's 205 distinct combinations of label, Qcode and BOLD id, finds no BOLD claim
  on the Qcode for the other 67, and contradicts none. The curation edited both columns heavily: 625 rows
  carry a `BOLD_ID` (1,858 before) and 599 an `ecotaxa_ID` (1,523 before), and `ecotaxa_ID` now mixes two
  identifier spaces (KI-35).

## Results

1,530 findings: **18 ERROR**, **205 WARN**, **1,307 INFO**.

| severity | check | n | meaning |
|---|---|---:|---|
| ERROR | `wikidata_name_mismatch` | 5 | neither P225 nor the English label matches the label |
| ERROR | `worms_lineage_contradiction` | 5 | a CSV rank name is absent from the AphiaID's WoRMS classification |
| ERROR | `ncbi_name_mismatch` | 4 | the taxid names neither the label nor an NCBI synonym of it |
| ERROR | `worms_name_mismatch` | 4 | the AphiaID names neither the label nor its accepted synonym |
| WARN | `ncbi_rank_slot_drift` | 81 | NCBI knows the name but places it at another rank |
| WARN | `ncbi_lineage_contradiction` | 67 | a CSV rank name is absent from the taxid's NCBI lineage |
| WARN | `worms_status_not_accepted` | 34 | the AphiaID is valid but WoRMS does not give its name the status `accepted`; 27 of the 34 are `unassessed` |
| WARN | `id_reused_across_taxa` | 9 | one identifier is stamped on more than one distinct label |
| WARN | `wikidata_ncbi_claim_divergence` | 5 | Wikidata now asserts a different NCBI id than the CSV holds |
| WARN | `wikidata_worms_claim_divergence` | 4 | Wikidata now asserts a different WoRMS id than the CSV holds |
| WARN | `wikidata_rank_mismatch` | 2 | P105 disagrees with the deepest populated CSV rank |
| WARN | `authority_depth_disagreement` | 1 | the two identifiers sit at different depths of the same lineage |
| WARN | `worms_id_coarser_than_label` | 1 | the AphiaID resolves to an ancestor of the labelled taxon |
| WARN | `worms_rank_slot_drift` | 1 | WoRMS knows the name but places it at another rank |
| INFO | `ncbi_higher_rank_divergence` | 1,137 | expected: NCBI has no Chromista/Heterokontophyta, so higher ranks cannot match |
| INFO | `wikidata_ncbi_claim_absent` | 109 | the Qcode carries no NCBI claim, so the harvest cannot be replayed |
| INFO | `wikidata_worms_claim_absent` | 34 | the Qcode carries no WoRMS claim, so the harvest cannot be replayed |
| INFO | `worms_rank_outside_seven` | 27 | the AphiaID's rank has no column in the seven-rank schema |

Six lines of the table as it stood before the curation are gone, because those checks find nothing any
more: `ncbi_lineage_contradiction` at ERROR severity (18 findings before), `authority_name_disagreement`
(5), `ncbi_id_unresolved` (1), `ncbi_id_coarser_than_label` (120), `wikidata_id_coarser_than_label` (80)
and `worms_rank_mismatch` (1). The three `…_id_coarser_than_label` checks together fell from 270 findings
to 1: in 233 of the 270 a species label carried the identifier of its genus, and the curation removed or
replaced nearly all of those identifiers.

### The two hand-found issues are resolved; their checks stay on watch

- **KI-8** (rank-column contamination) — the curation corrected all five documented instances, and none
  is reported any more. `rank_slot_drift` still fires 82 findings (81 from NCBI, 1 from WoRMS) for
  **13 distinct (name, rank-slot) combinations** across 79 taxa; before the curation it fired 131 findings
  for 23 combinations across 117 taxa. Ten of the 13, with 79 of the 82 findings, are a difference
  between registers rather than contamination: NCBI files the name at another rank, usually one the table
  has no column for, or as an unranked clade (`Order=anomopoda` is an infraorder there, 35 findings;
  `Kingdom=bacteria` a domain, 13; `Phylum=ochrophyta` a clade, 10), while WoRMS places it at exactly the
  rank of the CSV column on every one of those rows that also carries an AphiaID. The other three are
  `Family=actinophryidae` on *actinosphaerium nucleofilum*, which NCBI records as a class, and
  `Class=hexapoda` and `Order=siphonaptera` on *echidnophaga*, the row discussed below.
- **KI-13** (one external id on two distinct taxa) — resolved as well: the hand-found instance, NCBI
  418941, is on no row any more. `id_reused_across_taxa` fires **9 findings** instead of 95, all of one
  kind: each of the three association labels discussed below carries the three identifiers of a
  single-organism label (`chaetoceros`, `ciliophora`, `climacodium`).

## The ten defects worth correcting: nine corrected, one left

Before the curation, 30 taxa carried an ERROR-severity finding: 20 were expected differences between
registers (nomenclature that has moved, or a register whose own classification is incomplete) and 10 were
genuine defects. The taxonomists corrected nine of the ten.

| taxon | the defect | what the curation did | ERROR left |
|---|---|---|---|
| *actinosphaerium nucleofilum* | `aphia_ID` 590589 was the family Actinophryidae, not the species | removed the `aphia_ID`; Family is now `actinophryidae` | none |
| *ascomorpha* | Family `gastropoidae` was a misspelling | Family is now `gastropodidae` | none |
| *asterolamprales* | `NCBI_ID` 941245 no longer resolved at NCBI | removed the `NCBI_ID` on all 4 rows | none |
| *echidnophaga* | `aphia_ID` 112045 is a foraminiferan genus, not a flea | nothing: the row was not in the curation sheet (KI-34) | **all 5** |
| *haslea silbo* | `wikidata_ID` Q123283803 was the item of the paper describing the species | removed the `wikidata_ID` | none |
| *kapelodinium vestifici* | `wikidata_ID` Q25364681 was the genus Torodinium | removed the `wikidata_ID` | none |
| *radiozoa* | `NCBI_ID` 543769 was the clade Rhizaria, the parent of the row's taxon | removed the `NCBI_ID` on all 7 rows | none |
| *simocephalus serrulatus* | Family `daphniida` was not a family name | Family is now `daphniidae`, Order `anomopoda` | none |
| *simocephalus vetulus* | Family `daphniida` was not a family name | Family is now `daphniidae`, Order `anomopoda` | none |
| *sinodiaptomus valkano* | the Species epithet was truncated | the row is now *sinodiaptomus valkanovi* | none |

None of the 20 expected differences produces an ERROR any more either. The curation removed the
identifier whose register names the taxon differently on nine taxa (the `NCBI_ID` of *ceratoneis
closterium*, *cyanobacteria*, *leptocylindrus mediterraneus*, *lioloma pacificum*, *odontella
mobiliensis*, *odontella sinensis*, *pyrosomatida* and *zoothamniidae*, the `wikidata_ID` of *discosphaera
tubifera*); moved three to the name WoRMS and NCBI now use (*gonyaulax verior* is now *sourniaea
diacantha*, *heterocapsa triquetra* is *kryptoperidinium triquetrum*, *tontonia gracillima* is
*paratontonia gracillima*); corrected the Order cell of two (*collotheca*: `collothecaceae`; *vorticella*:
`sessilida`); relabelled the rows of two without lineage or identifiers (*helix aspersa* is now
`unclassified`, the two *polycystina* rows are `cytocladus` and `orodaria`); and, on the last four
(*branchiostoma lanceolatum*, *katablepharis remigera*, *mediopyxis*, *pseliodinium fusus*), blanked the
rank cells that WoRMS's own classification leaves empty or fills with an *incertae sedis* placeholder, and
set the Phylum of *mediopyxis* to WoRMS's `bacillariophyta`. That leaves those five rows with a skipped
rank (KI-36).

### What is flagged now

Six taxa carry the 18 ERROR findings. All 18 are recorded in `AUTHORITY_WAIVERS.json` with a category and
a justification; nothing is silently accepted.

| taxon | category | columns flagged | what the registers record | rows | datasets |
|---|---|---|---|---:|---|
| *echidnophaga* | `defect_wrong_identifier` | `aphia_ID` | aphia_ID 112045 is the foraminiferan genus Siphonaptera (Chromista > Foraminifera > Hauerinidae, itself unaccepted for Siphonaperta), not the flea order Siphonaptera the row sits under. A homonym collision picked the wrong register entry; NCBI 475928 and Q10479055 both correctly give the flea genus Echidnophaga | 1 | global_uvp5 |
| *tripos_muelleri_like* | `defect_csv_cell` | `NCBI_ID`, `aphia_ID`, `wikidata_ID` | WoRMS 495363, NCBI 2283694 and Q2185166 all record the species Tripos muelleri and are mutually consistent. The label is not a name a register can match: it carries the qualifier (`_like`), and the row has no lineage. The 24 other rows whose label ends in `_like` carry no lineage and no WoRMS, NCBI or Wikidata identifier | 1 | medplanktonset |
| *chaetoceros inter. calothrix* | `association_label` | `NCBI_ID`, `aphia_ID`, `wikidata_ID` | WoRMS 148985, NCBI 49237 and Q1761179 all record the diatom genus Chaetoceros, one of the two organisms the label names; the label `chaetoceros` carries the same three identifiers | 1 | tara_pacific_bongo |
| *chaetoceros inter ciliate* | `association_label` | `NCBI_ID`, `aphia_ID`, `wikidata_ID` | WoRMS 11, NCBI 5878 and Q106345 all record the phylum Ciliophora, here the other partner and not the diatom; the label `ciliophora` carries the same three identifiers | 1 | tara_pacific_bongo |
| *climacodium crocosphaera* | `association_label` | `NCBI_ID`, `aphia_ID`, `wikidata_ID` | WoRMS 196803, NCBI 2022333 and Q25366289 all record the diatom genus Climacodium; the label `climacodium` carries the same three identifiers | 2 | flowcamnet, tara_pacific_decknet |
| *alciopini* | `nomenclature_drift` | `wikidata_ID` | Q3920721 is the Wikidata item Alciopidae, rank family. Its own WoRMS claim is 932, the `aphia_ID` of the row, which WoRMS records as the tribe Alciopini: one entry under two names and ranks | 1 | tara_pacific_manta |

Two of the six are genuine defects. Three are **association labels**, a category this curation made
necessary: the label names two organisms at once, which is not a taxon, and the row carries the
identifiers of one of the two. An identifier that denotes one taxon cannot carry such a name, so the open
question is which organism the row should denote, and the three labels do not answer it the same way. The
sixth is an expected difference between registers; the second category of expected differences,
`register_silence` (a register whose own classification is incomplete), is empty now.

The *echidnophaga* row alone carries 12 of the 1,530 findings. Besides the five ERRORs it is the only row
reported by `worms_id_coarser_than_label`, `authority_depth_disagreement` and `worms_rank_slot_drift`, and
the only one whose AphiaID WoRMS marks `unaccepted`.

The table in this repository is curated by hand by the project's taxonomists and is the source of truth.
What the cross-check finds is therefore put to them and recorded, never corrected by a script: KI-34 covers
the rows the curation sheet did not contain, *echidnophaga* among them, and KI-37 the other five taxa. The
dataset published on HuggingFace Hub is a separate matter: it stays frozen and carries the taxonomy from
before the curation until a build that took its taxonomy from the curated table is pushed to the Hub
(KI-33).

## Findings per source dataset

A finding is attributed to every source dataset whose rows carry the taxon, so one shared taxon counts
once per dataset. The nine `id_reused_across_taxa` findings concern two labels each and are attributed to
no dataset. `authority_findings_by_dataset.csv` holds the same table with the ERROR findings per 100 rows.

| dataset | CSV rows | ERROR | WARN |
|---|---:|---:|---:|
| tara_pacific_bongo | 137 | 6 | 10 |
| global_uvp5 | 254 | 5 | 19 |
| medplanktonset | 139 | 3 | 31 |
| flowcamnet | 93 | 3 | 10 |
| tara_pacific_decknet | 132 | 3 | 17 |
| tara_pacific_manta | 172 | 1 | 4 |
| planktonset1.0 | 121 | 0 | 3 |
| zooscan | 120 | 0 | 8 |
| planktoscope | 266 | 0 | 47 |
| isiisnet | 32 | 0 | 1 |
| uvp6net | 54 | 0 | 2 |
| zoocamnet | 93 | 0 | 13 |
| lensless | 10 | 0 | 4 |
| whoi | 103 | 0 | 16 |
| syke_ifcb_2022 | 50 | 0 | 25 |
| zoolake | 35 | 0 | 9 |
| jedioceans | 95 | 0 | 1 |
| sykezooscan2024 | 20 | 0 | 6 |
| frepj | 229 | 0 | 57 |
| daplankton | 44 | 0 | 16 |
| tara_pacific_hsn | 159 | 0 | 4 |

## Re-running

```bash
# network stage: re-harvest all three registers into authority_snapshot.json
uv run python -m planktonzilla.planktonzilla_dataset.utils.verify_taxonomy_ids --refresh-snapshot

# network-free stage: cross-check the CSV against the committed snapshot
uv run python -m planktonzilla.planktonzilla_dataset.utils.verify_taxonomy_ids --report
```

Refresh the snapshot whenever the CSV changes (the suite fails if its sha256 no longer matches) or
periodically to pick up register revisions. A newly appearing ERROR finding arrives unwaived and turns
`tests/test_taxonomy_authority_crosschecks.py` red, which is the intended behaviour: it is reviewed and
recorded in `AUTHORITY_WAIVERS.json` with a category and a justification, and a genuine defect is put to
the taxonomists, who correct the table in their next curation. A waiver whose finding has disappeared
turns the suite red as well, and is removed.

The suite also pins the adjudicated state as a whole, in
`test_the_shipped_inventory_is_exactly_what_was_adjudicated`: the findings per severity and per check (the
Results table above, line for line), the waivers per category, the six flagged taxa, and the snapshot the
waiver file says it was adjudicated against. After a refresh, read the new findings first; then update
those literals and the two dates at the top of the waiver file (`adjudicated_utc`,
`snapshot_generated_utc`).

`--report` rewrites `authority_findings.csv` and nothing else. Three things next to it have no generator
in the repository and are derived from that table by hand: `authority_findings_by_dataset.csv` (one line
per dataset in the order the datasets first appear in the taxonomy CSV, then sorted by ERROR count,
largest first, ties keeping that order), the figure below, and this document.

![Verification summary](authority_verification.png)

*Panel a: the distinct identifiers of each register's own column, by the worst finding that register
raised on them. Wikidata: 786 checked, 779 with nothing above INFO (grey), 2 with a WARN (orange), 5 with
an ERROR (red). WoRMS: 818 checked, 780 / 33 / 5. NCBI: 706 checked, 564 / 138 / 4. Panel b: the six taxa
that carry an ERROR finding, by waiver category; 945 is the number of distinct taxon assertions in the
table.*
