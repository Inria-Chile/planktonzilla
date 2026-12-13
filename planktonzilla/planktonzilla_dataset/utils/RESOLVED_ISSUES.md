# Resolved Issues — dataset generation (`planktonzilla/planktonzilla_dataset`)

Entries from [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) that are **resolved and verified**, moved
here so that file lists only what is still true. An entry is resolved in one of two ways: a
defect of the code is **fixed** in the code, and a defect in the values of the taxonomy table,
`planktonzilla_taxonomy.csv`, is **corrected** in the table by a curation of the data. Nothing
is deleted: each entry is reproduced verbatim, including its caveats, because the record of
*why* a fix or a correction was made is what stops it being undone.

**KI numbers are never reused or renumbered.** Commits, code comments and tests cite them —
`generate_planktonzilla.py` carries the `# KNOWN ISSUE` block that KI-16 records,
`tests/test_dataset_import_configs.py` names KI-16 above the five tests that pin the fix of
KI-25, and `tests/test_taxonomy_known_issues.py` names KI-8 to KI-13 and KI-34 to KI-37 in
its tests. A number appearing here rather than in `KNOWN_ISSUES.md` means *resolved*, not
*withdrawn*.

The tests that file holds for a known issue are of two kinds, and the entries below use both
words. A **pin** asserts an open entry exactly as it stands, whether a defect or a question the
taxonomists have still to answer, so that the table cannot change under it unnoticed: KI-12 and
KI-34 to KI-37 are pinned. A **regression guard** asserts that a resolved defect has not come
back: KI-8, KI-9, KI-10, KI-11 and KI-13 are guarded.

**Four entries were moved here on 2026-12-12: KI-8, KI-9, KI-10 and KI-13.** They are the
first that a curation of the data resolved. In *the team's manual curation of 2026-12-12* the
project's taxonomists reviewed and corrected by hand a spreadsheet that held 2,006 of the
table's 2,358 rows, and the spreadsheet's values were applied to the table as they stand. The
other 352 rows were not reviewed; 32 of them changed all the same, in lineage or identifiers
only, because an unreviewed row takes those from the reviewed rows of its label.
`KNOWN_ISSUES.md` records the curation and its rules as **KI-33**, and what it left open as
KI-34 to KI-37. How to read the four:

- Each entry is copied from `KNOWN_ISSUES.md` byte for byte. A horizontal rule ends the copy;
  the note below it was written on 2026-12-12 and says what the curation did to every row the
  entry names, what is left and where that is recorded, and which test keeps the entry closed.
- **Today:** in these entries is 2026-07-13, the day they were recorded, when the table had
  1,485 rows. Their row numbers count data rows from 0, so row *n* is line *n* + 2 of the CSV.
  The curation added, removed and moved no row, so the numbers still address the same rows;
  the notes give each row's key as well, `Dataset/Raw_Labels`.
- The notes report many `BOLD_ID` and `ecotaxa_ID` cells as emptied. That is not particular
  to these rows: the table had 1,858 filled `BOLD_ID` cells and 1,523 filled `ecotaxa_ID`
  cells before the curation, and has 625 and 599 now.
- *Resolved* has a limit for these four. It is stated once, under *Live follow-ups that
  survived their entry*, the next section.

## Live follow-ups that survived their entry

Two obligations outlived the fixes they belong to. They are **open**, and are listed in
`KNOWN_ISSUES.md`'s index so they are not lost by being archived here:

- ~~**KI-17**~~ — **discharged 2026-08-28.** MedPlanktonSet's importer was written against an
  unverifiable archive layout (Zenodo was unreachable), so its first real run had to be
  checked. It has now run: the imagefolder holds exactly **139** class directories, matching
  the 139 `medplanktonset` rows in `planktonzilla_taxonomy.csv`. `find_class_root` picked the
  right level.
- **KI-21 / KI-24** — `zoolake` and `jedioceans` are verified for **reachability and archive
  shape only**; neither has completed a full import. KI-25 removed one known blocker on that
  path, which is not the same as having run it.
- **KI-23** — `ensure_license_columns` adds two columns the published planktonzilla-17M does
  not have. Deriving them is safe; **re-pushing** the artifact from that schema is the part
  still gated.

The four entries that the team's manual curation of 2026-12-12 (KI-33) resolved leave more
behind. All of it is **open**; where `KNOWN_ISSUES.md` has an entry for it, the number is
given:

- **KI-8, KI-9, KI-10, KI-13 — resolved in the repository's table, not in the published
  dataset.** Each of the four carries the verdict *Document only*. `KNOWN_ISSUES.md` closed
  its record of the audit that found them with the condition for anything more: "Fixing any
  KI-8..KI-13 data item changes frozen output — gate on a golden-output diff against the
  published HuggingFace reference (`HARDEN-01` / `HARDEN-02`)." *Frozen output* there is the
  dataset published on HuggingFace Hub, the two identifiers are the project's requirement
  numbers for that gate, and KI-8 repeats the gate in its last line. The condition was not
  met. The golden-output diff, a harness that would compare a build of the dataset with the
  published one, still does not exist, and the values were corrected without it. What was
  corrected is the table in the repository, which is therefore no longer frozen. The
  artifacts published on HuggingFace Hub, the dataset `project-oceania/planktonzilla-17M` and
  the models trained on it, are still frozen: nothing was rebuilt, and the published dataset
  keeps the old values until a build that took its taxonomy from the table is pushed to the Hub;
  any `pz_planktonzilla` run with a `base` takes its taxonomy from the table by default
  (**KI-33**). `samples.json`, the scan of that dataset bundled with the repository, still
  counts 49,209 `zoocamnet` images as `clupeiformes` and 32 `planktoscope` images as
  `neomoelleria cornuta`, two labels the table no longer contains.
- **KI-8** — three of its four rows were repaired by emptying a rank cell, so they skip a
  rank now: **KI-36**.
- **KI-10** — four groups of rows still carry both values of `plankton`. The entry's note
  lists them and `test_ki10_residual_plankton_flag_splits` pins them; two of the four hinge
  on rows the taxonomists did not review, **KI-34**.
- **KI-13** — ten identifiers still sit on two labels each: nine on the three association
  labels of **KI-37**, one on rows of **KI-34**. And `ecotaxa_ID` no longer holds one value
  per label: **KI-35**.

---

## KI-8 — Rank-column contamination: a taxon in a rank slot its suffix contradicts

**Where:** rows 945 (`neomoelleria cornuta`), 153 (`azadinium caudatum`), 1126
(`pseudochattonella farcimen`), 817 (`katablepharis remigera`).

**Today:** a taxon name is placed in a rank column that its own name-suffix contradicts,
disagreeing with the same name's placement in dozens–hundreds of other rows:

- row 945: `bacillariophyceae` (a `-phyceae` **class**, correctly in `Class` in 225 other
  rows) is duplicated into both `Order` **and** `Family`.
- row 153: `dinophyceae` (**class**) appears in `Order` as well as `Class`.
- row 1126: `florenciellales` (an `-ales` **order**) appears in `Family` as well as `Order`.
- row 817: `cryptophyta` (a **phylum**) appears in `Class` (should be `cryptophyceae`).

**Frozen-output risk: data-side.** Correcting the slot changes that row's lineage in the
published table. Document only. → data fix gated on a golden diff (`HARDEN-01`).

---

**Resolved in the repository's table by the team's manual curation of 2026-12-12 (KI-33 in
`KNOWN_ISSUES.md`) — a correction of the data, not of code.** What *resolved* does not cover
is stated once, under *Live follow-ups that survived their entry*. The curation relabelled
one of the four rows and repaired the other three by emptying the cell that held the stray
name:

- row 945 (`planktoscope/Eucampia cornuta`): `proposed_label` `neomoelleria cornuta` →
  `eucampia cornuta`, the species the source label names. `Order` and `Family`, both
  `bacillariophyceae`, are now `hemiaulales` and `hemiaulaceae`; `Genus` `neomoelleria` →
  `eucampia`. The identifiers follow the label: `wikidata_ID` `Q2878349` → `Q68377307`,
  `aphia_ID` `1324082.0` → `248058.0`, `NCBI_ID` `33849.0` → `1527828.0`; `BOLD_ID`
  `74456.0` and `ecotaxa_ID` `711` were emptied. The row now equals row 664
  (`medplanktonset/Eucampia_cornuta`), the only other row of that label, in every cell
  outside its key.
- row 153 (`medplanktonset/Azadinium_caudatum`): `Order` `dinophyceae` → empty; `Class` keeps
  `dinophyceae`. `BOLD_ID` `706282.0` and `ecotaxa_ID` `240` were emptied.
- row 1126 (`whoi/Pseudochattonella_farcimen`): `Family` `florenciellales` → empty; `Order`
  keeps `florenciellales`. `BOLD_ID` `603954.0` was emptied.
- row 817 (`syke_ifcb_2022/Katablepharis_remigera`): `Class` `cryptophyta` → empty, not
  `cryptophyceae` as the entry proposed, and `Order` `kathablepharidacea` → empty as well;
  `Phylum` keeps `cryptophyta`. `BOLD_ID` `99173.0` was emptied.

A fifth row had the defect of row 817 and received the same correction, cell for cell: row
1739 (`daplankton/Katablepharis_remigera`). The entry does not name it because the
`daplankton` rows were appended to the table after it was written.

**What is left: three of the four rows now skip a rank — KI-36.** Rows 153, 817 and 1126, and
row 1739 with them, leave a rank empty above a populated one: `Order` on row 153, `Class` and
`Order` on rows 817 and 1739, `Family` on row 1126. No row of the table did before the
curation; 49 rows under 23 labels do now. `KNOWN_ISSUES.md` records them as **KI-36**, and
`test_ki36_rank_gaps` pins them.

**Guard.** `tests/test_taxonomy_known_issues.py::test_ki8_no_rank_column_contamination` keeps
the entry closed. It asserts that each of the four names sits only in the column its suffix
calls for — `bacillariophyceae` and `dinophyceae` in `Class` (267 and 224 rows),
`florenciellales` in `Order` (1 row), `cryptophyta` in `Phylum` (10 rows) — that no name
ending in `-phyceae`, `-ales`, `-phyta` or `-idae` sits outside `Class`, `Order`, `Phylum` or
`Family` respectively, and that the only names in two rank columns are `porpita` and `tripos`,
each a genus name that is also a species epithet (*Porpita porpita*, *Dinophysis tripos*).
Eight names stood in more than one rank column before the curation.

## KI-9 — Uppercase value in a normalized column

**Where:** row 671 (Dataset=`global_uvp5`, Raw_Labels=`Eukaryota`).

**Today:** `proposed_label='Eukaryota'` — the *only* value with an uppercase letter across
every normalized column (Kingdom..Species, `proposed_label`, `root_class`, `qualifier`) in all
1,485 rows; the convention is lowercase. (`Raw_Labels` legitimately preserves source casing.)
Should read `eukaryota`.

**Frozen-output risk: data-side.** A case-sensitive consumer keying on `proposed_label` treats
this as a distinct class; changing it alters the label set. Document only.

---

**Resolved in the repository's table by the team's manual curation of 2026-12-12 (KI-33 in
`KNOWN_ISSUES.md`) — a correction of the data, not of code.** What *resolved* does not cover
is stated once, under *Live follow-ups that survived their entry*. The curation changed one
cell of row 671 (`global_uvp5/Eukaryota`): `proposed_label` `Eukaryota` → `eukaryota`. No
other cell of the row changed. No cell of a normalized column holds an uppercase letter in
any of the table's 2,358 rows now; before the curation this one did.

**What is left:** nothing in the table. In the published dataset the label is on one image,
by `samples.json`, the scan of that dataset bundled with the repository; the scan folds case,
so it cannot show how that image spells it.

**Guard.** `tests/test_taxonomy_known_issues.py::test_ki9_no_uppercase_in_normalized_columns`
keeps the entry closed: it fails on any cell of a normalized column that is not lowercase.

## KI-10 — Contradictory `plankton` flag for identical fish-egg taxa

**Where:** rows 389/390 (`clupeiformes`, qualifier `egg`) and 645/646 (`engraulidae`,
qualifier `egg`).

**Today:** within each pair the rows are identical in `proposed_label`, `qualifier`, `living`,
`root_class`, and every `*_ID` column, yet one is `plankton=True` and the other `False`. Both
are fish eggs (ichthyoplankton), so no axis justifies the split. *Secondary (semantic, softer):*
for `teleostei`, adult `full_body` rows are `plankton=True` while `larvae` rows are `False` —
backwards, since larvae are the planktonic stage; this is a judgement call, not a strict
same-key contradiction.

**Frozen-output risk: data-side.** Correcting either flag changes the `plankton` column.
Document only.

---

**Resolved in the repository's table by the team's manual curation of 2026-12-12 (KI-33 in
`KNOWN_ISSUES.md`) — a correction of the data, not of code.** What *resolved* does not cover
is stated once, under *Live follow-ups that survived their entry*. The curation gave the four
rows four different labels and set the two that were `plankton=False` to `True`, so neither
pair is a pair any more:

- row 389 (`zoocamnet/egg_Engraudilae`): `proposed_label` `clupeiformes` → `engraulidae`;
  `Family` empty → `engraulidae`; `wikidata_ID` `Q193389` → `Q192662`, `aphia_ID`
  `10297.0` → `125465.0`, `NCBI_ID` `32446.0` → `43062.0`, `BOLD_ID` `253.0` → `1264.0`.
  `plankton` stays `True`.
- row 390 (`zoocamnet/egg_Sardina`): `proposed_label` `clupeiformes` → `sardina`; `Family`
  empty → `alosidae`, `Genus` empty → `sardina`; `plankton` `False` → `True`; `aphia_ID`
  `10297.0` → `125720.0`; `wikidata_ID` `Q193389`, `NCBI_ID` `32446.0` and `BOLD_ID` `253.0`
  were emptied.
- row 645 (`global_uvp5/egg unkn temp<Engraulidae temp`): `proposed_label` `engraulidae` →
  `actinopterygii`; `Class` `teleostei`, `Order` `clupeiformes` and `Family` `engraulidae`
  were emptied, which leaves the lineage `animalia` > `chordata`; `wikidata_ID` `Q192662` →
  `Q127282`, `aphia_ID` `125465.0` → `10194.0`, `NCBI_ID` `43062.0` → `7898.0`; `BOLD_ID`
  `1264.0` was emptied. `plankton` stays `True`.
- row 646 (`global_uvp5/egg 1 temp`): `proposed_label` `engraulidae` → `egg`, a label that
  names no taxon, so the row's five rank cells and four identifiers were emptied; `plankton`
  `False` → `True`.

No row is labelled `clupeiformes` any more, and row 389 is the only row labelled
`engraulidae`.

The softer second point went with it. The four `teleostei` rows with qualifier `larvae` —
rows 1315 to 1318, `planktonset1.0/fish_larvae_deep_body`, `…_medium_body`, `…_thin_body`
and `…_very_thin_body` — changed in the same cells: `proposed_label` `teleostei` →
`chordata`, `Class` `teleostei` → empty, `plankton` `False` → `True`, and the identifiers
`Q204861`, `293496.0`, `32443.0` and `2676441.0` → `Q10915`, `1821.0`, `7711.0` and `18.0`,
those of every `chordata` row. The one `teleostei` row with qualifier `full_body` (row 1314,
`global_uvp5/Teleostei`) is unchanged and `plankton=True`. No row with qualifier `larvae` is
`plankton=False` now; nine were.

**What is left: four groups of rows still carry both values of `plankton`.** Group the rows
by `proposed_label`, `qualifier` and `root_class`, which is the shape of this entry. Four
groups held both `True` and `False` before the curation: the two pairs above, `chordata` /
`full_body` and `hexapoda` / `full_body`. Four do now, the `chordata` group and three that
the curation created:

- `chordata` / `full_body` (3 rows): `False` on `jedioceans/LClass_32.1Adult_Fish` and
  `zoolake/fish`, as before the curation.
- `cnidaria` / `full_body` (9 rows): `False` on `jedioceans/LClass_31.Polyp` and
  `jedioceans/LClass_Polyp`. Both were `True` before the curation, which set them to `False`.
- `egg` / `egg` (18 rows): `False` on `global_uvp5/like<egg` alone. All 17 rows labelled `egg`
  were `False` before; the curation set 16 of them to `True` and added row 646.
- `mix` / `mix` (3 rows): `False` on `jedioceans/LClass_multiple` alone. All three were
  `False` before; the curation set the other two to `True`.

The first two are the taxonomists' own values on rows they reviewed: fish and polyps are
flagged as not plankton while the other rows of their group are, which reads as a statement
about the specimen rather than a contradiction about the taxon. The last two exist because
of what the review covered: `global_uvp5/like<egg` and `jedioceans/LClass_multiple` were not
in the reviewed spreadsheet, so they kept the old flag while every reviewed row of their
label changed. They are two of the fourteen living rows the spreadsheet left out, which
`KNOWN_ISSUES.md` records as **KI-34**. The `hexapoda` group is gone because its one `True`
row is labelled `chaeteessa` now; its three `False` rows are labelled `insecta` and are
still `False`. All four groups are pinned, row by row, by
`test_ki10_residual_plankton_flag_splits`.

**Guard.**
`tests/test_taxonomy_known_issues.py::test_ki10_no_fish_egg_plankton_flag_contradiction` keeps
the entry closed: among the rows with qualifier `egg`, none may be labelled `clupeiformes`,
and those labelled `engraulidae` (row 389 alone) must all be `plankton=True`.

## KI-11 — `qualifier` values outside the documented enumeration

**Where:** rows 122 (`part_carapace`), 446 & 512 (`part_skin`), 969 (`part_trunk`).

**Today:** the documented qualifier set is {`full_body`, `larvae`, `part`, `egg`, `like`,
`mix`, `part_tail`, `part_tentacle`, `part_head`, `parasite`, `part_leg`, `''`}. These four
rows use `part_carapace` / `part_skin` / `part_trunk`, which follow the `part_*` pattern and
are correctly `root_class=detritus` / `plankton=False` / `living=False`. The data is
internally consistent — the **enumeration is incomplete**.

**Frozen-output risk: none (docs/validator only).** Widening the documented set / any validator
to include these three values is not a data change. Lowest-risk item.

**Resolved 2026-07-13 (260713-n3e).** Investigation confirmed the repo had **no** qualifier
enumeration or validator — the generation pipeline only casts `qualifier` to string
(`generate_planktonzilla.py`), never validates its values. An authoritative vocabulary
`QUALIFIERS` (all 14 non-empty values, including `part_carapace` / `part_skin` / `part_trunk`)
was added to `planktonzilla_dataset/constants.py`; an empty cell means "unqualified". **No CSV
data changed** — this is documentation/validation only. Conformance (every CSV `qualifier` ∈
`QUALIFIERS`) is now pinned by `tests/test_taxonomy_known_issues.py`, which will fail if a
future CSV introduces an unrecognized qualifier without updating the constant.

*Superseded detail (2026-12-12):* `QUALIFIERS` no longer has the 14 values counted above. The
team's manual curation of 2026-12-12 (KI-33 in `KNOWN_ISSUES.md`) brought six qualifiers into
the table — `juvenile` (19 rows), `chain` (19), `colony` (10), `brooding` (4), `poor_focus`
(3) and `resting_stage` (2) — and the constant was widened with them in the same change, to
20 values, every one of which the table uses. That is the case the conformance test exists
for: without the widening, `test_ki11_qualifier_vocabulary_complete` fails on the curated
table. The four rows named above keep their `qualifier`, `root_class`, `plankton` and
`living`; they are among the 338 non-living rows, none of which the taxonomists reviewed.
The empty cell is no longer confined to non-living rows: 253 rows had one before the
curation, all of them non-living, and 246 non-living rows and 11 living rows have one now.
The eleven are an item of KI-37 in `KNOWN_ISSUES.md`, pinned by
`test_ki37_living_rows_with_a_blank_qualifier`.

## KI-13 — External ID reused across distinct taxa

**Where:** `NCBI_ID` `418941.0` (`discosphaera tubifera` + `rhabdosphaera clavigera`),
`418932.0` (`calciopappus caudatus` + `ophiaster`), `2723146.0` (`gonyaulax verior` +
`sourniaea diacantha`); `wikidata_ID` `Q25364681` (1 genuine collision).

**Today:** these taxid / QID values are stamped on genuinely different taxa (their other ID
columns differ, confirming distinctness). A larger bucket — ~25 NCBI, 5 aphia, 6 wikidata
cases — is **coarse-rank propagation**: a parent's ID reused on descendant/species rows (e.g.
the genus `chaetoceros` taxid on `chaetoceros dadayi`), an ID-**precision** limitation rather
than a hard error; and a few apparent collisions are real taxonomic **synonyms** correctly
sharing one taxid (e.g. `ceratoneis closterium` ≡ `cylindrotheca closterium`). The **forward**
direction is clean — no taxon carries two IDs in any column.

**Frozen-output risk: data-side.** Correcting an ID changes the published `*_ID` columns.
Document only.

---

**Resolved in the repository's table by the team's manual curation of 2026-12-12 (KI-33 in
`KNOWN_ISSUES.md`) — a correction of the data, not of code.** What *resolved* does not cover
is stated once, under *Live follow-ups that survived their entry*. The curation ended each of
the four collisions the entry names, either by emptying the cell or by giving the two rows
one label:

- `NCBI_ID` `418941.0` — emptied on both rows, so it is on no row now. Row 602
  (`medplanktonset/Discosphaera_tubifera`) also lost `wikidata_ID` `Q23059044` and `BOLD_ID`
  `730257.0`; row 1175 (`medplanktonset/Rhabdosphaera_clavigera`) lost `BOLD_ID` `546920.0`.
- `NCBI_ID` `418932.0` — emptied on both rows, so it is on no row now: row 231
  (`medplanktonset/Calciopappus_caudatus`) and row 983 (`medplanktonset/Ophiaster_spp`). So
  was `BOLD_ID` `163626.0`, which the two rows shared as well.
- `NCBI_ID` `2723146.0` — kept on both rows, which carry one label now. Row 738
  (`syke_ifcb_2022/Gonyaulax_verior`) was relabelled `gonyaulax verior` →
  `sourniaea diacantha`: `Family` `gonyaulacaceae` → `lingulodiniaceae`, `Genus`
  `gonyaulax` → `sourniaea`, `Species` `verior` → `diacantha`, `aphia_ID` `110045.0` →
  `1760858.0`. It now equals row 1281 (`medplanktonset/Sourniaea_diacantha`) in every cell
  outside its key. Both rows lost their `wikidata_ID` (`Q68447632`, `Q106456471`), their
  `BOLD_ID` (`317053.0`, `317024.0`) and `ecotaxa_ID` `240`.
- `wikidata_ID` `Q25364681` — the collision the entry counts without naming it was between
  `kapelodinium vestifici` (row 813, `medplanktonset/Kapelodinium_vestifici`) and `torodinium`
  (row 1366, `medplanktonset/Torodinium_spp`). The cell was emptied on row 813 and kept on
  row 1366. Both rows lost their `BOLD_ID` (`317011.0`, `317016.0`) and `ecotaxa_ID` `240`.

On these eight rows no label and no `aphia_ID` changed other than row 738's.

The larger bucket the entry describes went the same way. Counted over the whole table, 47
`NCBI_ID`, 22 `aphia_ID`, 26 `wikidata_ID` and 73 `BOLD_ID` values sat on more than one
`proposed_label` before the curation; 3, 3, 3 and 1 do now. (The entry's own figures are
smaller because the table had 1,485 rows when it was written; on those rows the four counts
were 28, 5, 7 and 57.) Its two examples: `chaetoceros dadayi` (row 284,
`planktoscope/Chaetoceros dadayi`) no longer carries the identifiers of the genus —
`aphia_ID` `148985.0` → `465390.0`, the species' own, and `NCBI_ID` `49237.0` and `BOLD_ID`
`87566.0` emptied; the row also lost `ecotaxa_ID` `734` and its `Order` cell,
`chaetocerotanae`, which makes it one of the rows of KI-36. And `NCBI_ID` `2856.0`, which
the synonyms `ceratoneis closterium` and `cylindrotheca closterium` shared, is on no row: it
was emptied on row 263 (`syke_ifcb_2022/Ceratoneis_closterium`), with `BOLD_ID` `74458.0`
and `ecotaxa_ID` `711`, and row 501 (`medplanktonset/Cylindrotheca_closterium-like`) became
the label `cylindrotheca_closterium_like`, with no lineage and no identifier.

**What is left: ten identifiers that still sit on two labels each.**

- Nine belong to three *association labels*: labels that name two organisms found together
  rather than one taxon, and that carry the lineage and identifiers of one of the two.
  `chaetoceros inter. calothrix` carries those of the diatom genus `chaetoceros` (`Q1761179`,
  `148985.0`, `49237.0`), `chaetoceros inter ciliate` those of `ciliophora` (`Q106345`, `11.0`,
  `5878.0`), and `climacodium crocosphaera` those of the diatom genus `climacodium`
  (`Q25366289`, `196803.0`, `2022333.0`). The third label shared its identifiers before the
  curation; the first two had none, and the curation entered them. `KNOWN_ISSUES.md` records
  the three as an item of **KI-37**.
- The tenth is `BOLD_ID` `20.0`, on `arthropoda` (15 rows) and `hexapoda` (2 rows), the two
  labels it was on before the curation. None of those 17 rows was in the reviewed
  spreadsheet: **KI-34**.

The entry's last sentence, that no taxon carries two IDs in any column, still holds for
`wikidata_ID`, `aphia_ID`, `NCBI_ID` and `BOLD_ID`, and more strictly than before: no label is
filled on some of its rows and empty on others, where six labels were in each of the four
columns. It no longer holds for `ecotaxa_ID`, in which 43 labels now carry more than one
value: **KI-35**.

**Guard.**
`tests/test_taxonomy_known_issues.py::test_ki13_no_id_shared_by_two_labels_beyond_the_residue`
keeps the entry closed: `418941.0` must be on no row, and the identifiers that sit on two
labels must be exactly the ten above, so an eleventh turns the suite red.
`test_forward_id_mapping_is_clean` guards the last sentence in the four columns where it
holds, and `test_ki35_ecotaxa_id_mixes_two_id_spaces` pins `ecotaxa_ID`.

## KI-17 — Two `dataset_import` configs named classes that do not exist

**Where:** `configs/dataset_import/medplanktonset.yaml`, `configs/dataset_import/sykezooscan2024.yaml`.

**Was:** `medplanktonset.yaml` targeted `MedPlanktonSetDatasetImporter`, which had never been
written, and `sykezooscan2024.yaml` targeted `SYKEZooScan2024` instead of
`SYKEZooScan2024DatasetImporter`. `medplanktonset` is the **5th of the 15 active entries** in
the `datasets` registry, so a full build died partway through — after four sources had already
been downloaded and processed. (It was the 5th of 12 when this was recorded; `zoolake`,
`jedioceans` and `sykezooscan2024` were appended later — see KI-24 — which left its index
unchanged.)

**Resolved.** The `sykezooscan2024` target is corrected, and `MedPlanktonSetDatasetImporter` is
implemented. `tests/test_dataset_import_configs.py` now instantiates every config in the group,
so a `_target_` naming a missing class fails in CI instead of mid-build.

**Frozen-output risk: none.** Both configs named classes that could not be instantiated, so
neither ever produced a row. Fixing them changes what a build *reaches*, not what it emits.

**Caveat on the new importer:** the internal layout of MedPlanktonSet's `IFCB_images.zip` could
not be verified — Zenodo was unreachable from the environment it was written in. Rather than
hard-code a guessed path from the extraction root to the class folders (as its sibling importers
do), it locates them with `find_class_root`, which scans for the directory whose subdirectories
hold images. That is layout-independent and covered by tests, but **the first real run should
still be checked**: its reported class count should match the 139 `medplanktonset` rows in
`planktonzilla_taxonomy.csv`. A mismatch means the scan picked the wrong level.

**Checked, and it holds (2026-08-28).** MedPlanktonSet has since had a real run against the
live Zenodo archive, and `medplanktonsetdatasetimporter_imagefolder` holds exactly **139**
class directories — equal to the 139 `medplanktonset` rows in the taxonomy CSV. The guessed
layout was never relied on, and `find_class_root` resolved the real one correctly. This
caveat is discharged.

## KI-18 — A Hub push that never succeeded reported success

**Where:** `dataset_importer.py` `_push_to_hub`.

**Was:** the retry loop caught every exception per attempt and logged a warning. After the
last attempt it fell through to `update_dataset_metadata()` and returned normally, so a push
that never succeeded looked like a successful one — and the dataset card was refreshed for a
dataset that was never uploaded.

**Resolved.** The last error is retained and re-raised as a `RuntimeError` naming the attempt
count; `update_dataset_metadata()` is not reached on failure. Pinned by
`tests/test_dataset_import_configs.py::test_push_to_hub_raises_after_exhausting_retries`.

**Frozen-output risk: none.** Affects the per-source Hub push and its dataset card, not the
consolidated dataset's rows. The change is a failure that now surfaces rather than one that
was reported as success.

## KI-19 — `check_image_file_integrity` crashed on the layouts that need it

**Where:** `dataset_importer.py` `import_dataset`, the `check_image_file_integrity` block.

**Was:** a fixed two-level walk (`os.listdir(imagefolder)` then
`os.listdir(imagefolder / class_dir)`). On a **split** layout (`train/<class>/<image>`), which
`LenslessDatasetImporter` and `ZooLakeDatasetImporter` both produce, the inner entries are class
**directories**. `is_valid_image_file` returns False for a directory (`IsADirectoryError`
subclasses `OSError`, which `IOError` aliases), so the next line called `os.remove` on a
directory and raised uncaught. The adjacent warning was also missing its `f` prefix, so it
logged the literal text `{file}` / `{class_dir}`.

**Resolved.** The walk is now `rglob("*")` filtered to files, so it is layout-independent;
empty class folders left behind are cleaned up afterwards. Both fixed together since they sit
on adjacent lines. Off by default, so no published artifact is affected.

## KI-20 — The manual-download comment conflated three different identifiers

**Where:** `configs/generate_planktonzilla.yaml`, the commented block above `datasets`.

**Was:** the bullet read `jedi_oceans_cpics (import_name: jedi, redefiner: jedi, ...)`. The
leading token was actually the `import_name`, `import_name: jedi` was actually the *redefiner*
key, and the real `name` — which must equal the taxonomy CSV `Dataset` value — is a third
string, `jedioceans` (95 rows). Following the comment produced an entry that could not resolve.

**Resolved.** Replaced with a table naming all three identifiers per row, plus a note that
**5 of the 15** active entries have `name != import_name` (`whoi`/`whoi-plankton`,
`zooscan`/`zooscannet`, `planktonset1.0`/`planktonset1`, `global_uvp5`/`global_uvp5net`,
`jedioceans`/`jedi_oceans_cpics`). Comment only; the `datasets` table itself is unchanged.
The count read "4 of the 12" when recorded, before the three appends of KI-24.

## KI-21 — "Requires a manual download" was true of one source, not three

**Where:** `configs/generate_planktonzilla.yaml` (comment above `datasets`),
`generate_planktonzilla.py` (module docstring), `configs/dataset_import/{zoolake,
jedi_oceans_cpics,sykezooscan2024}.yaml`.

**Was:** all three omitted sources were documented as needing a hand-downloaded `.zip`
because of "anti-bot protection". The configs say otherwise:

- **`zoolake`** has a direct `download_uris` and **no** manual override. Nothing forces it
  manual — it is simply absent from the `datasets` table. The automatic path appears never
  to have been tried.
- **`jedioceans`** has a direct `download_uris` **and** a
  `manual_download_local_file_names` that shadows it (the manual branch is checked first in
  `_download_and_extract`), so the direct URL is never attempted either.
- **`sykezooscan2024`** is the only genuine case: `download_uris` was the empty string.
  Fairdata serves a generated package rather than a stable URL, so there was nothing to
  fetch.

**Resolved, and verified against the live services on 2026-08-01. None of the three needs
a manual download.**

- **`sykezooscan2024`** — `SYKEZooScan2024DatasetImporter` resolves the archive through
  the Fairdata Download API (`fairdata_pid`). Exercised end to end: resolved, downloaded
  the 79,363,785-byte package, unwrapped it, and produced 20 class folders / 22,753
  images matching the 20 `sykezooscan2024` rows in the taxonomy CSV exactly.
- **`zoolake`** — its `download_uris` serves a 492 MB `application/zip` whose first entry
  is `data/Fig_All_plankton_images.png`. Reachability and archive shape verified; a full
  import was not run.
- **`jedioceans`** — its `download_uris` serves a zip whose first entry is
  `CPICS_Validated/20141001-07.zip`, the nested layout its importer expects. The manual
  override that shadowed this now defaults to null. Same caveat: reachability and shape
  verified, full import not run.

The "anti-bot protection" premise was wrong for all three. What was actually true is that
one source (`sykezooscan2024`) had no direct URL because Fairdata packages on demand.

**Frozen-output risk: none by itself** — it corrects documentation and un-shadows a URL. But
it is the precondition for KI-24, which *does* change what a rebuild produces by making these
three active registry entries.

**Caveat that outlived this entry:** "reachability and archive shape verified, full import not
run" was the right hedge. For `zoolake` a full import would have failed — not on the download,
but on the imagefolder load. See **KI-25**.

## KI-22 — `SYKEZooScan2024DatasetImporter` globbed PlanktonSet1's path

**Where:** `dataset_importer.py` `SYKEZooScan2024DatasetImporter._prepare_imagefolder`.

**Was:** it globbed `0127422/2.3/data/FINAL_Plankton_Segments_12082014` — the NOAA
accession path belonging to **PlanktonSet1**, almost certainly copy-pasted. No such path
exists anywhere in the SYKE archive, so the loop iterated **nothing** and produced an
**empty imagefolder without raising**. Undetectable until now, because the source could
not be downloaded at all (KI-21), so the broken path was never reached.

**Today's real layout**, captured from the live download::

    <package>.zip
      SYKE-plankton_ZooScan_2024/readme.md
      SYKE-plankton_ZooScan_2024/SYKE-plankton_ZooScan_2024.zip     <- nested
        SYKE-plankton_ZooScan_2024/images/SYKE-plankton_ZooScan_2024/<class>/*.png
        SYKE-plankton_ZooScan_2024/class_splits/…
        __MACOSX/…

**Resolved.** The importer unwraps the nested archive, then locates the class folders with
`find_class_root` rather than a fixed path, so a re-release that renames a wrapper cannot
break it the same way. Pinned by
`tests/test_dataset_import_configs.py::test_syke_prepare_imagefolder_unwraps_the_nested_archive`
and by a test asserting the archive's 20 class names equal the CSV's 20 labels.

**Frozen-output risk: none.** The published dataset's rows for this source came from a build
that must have used a hand-downloaded archive, so nothing published was produced by the broken
path. Its 20 CSV rows are 20 of the 1,485.

*Superseded detail (2026-08-04):* this paragraph originally opened "`sykezooscan2024` is not
in the active `datasets` table", which was true when recorded and is **contradicted by KI-24
below** — it became an active entry the same day. The risk verdict is unaffected: it is
`none` because the broken path never produced published rows, not because the source was
inactive.

**Related improvement.** A missing hand-downloaded archive used to surface as an error from
inside `extract()` naming neither the file nor its source. `missing_manual_downloads()` /
`manual_download_instructions()` now report it up front — per source at import time, and
for a whole build via `pz_planktonzilla dry_run=true`, which lists every blocking archive
before anything is downloaded.

## KI-23 — The consolidated command could not perform the license migration

**Where:** `make_planktonzilla.py` `main`, against
`update_planktonzilla.add_license_columns`.

**Was:** an integration gap between the two changesets that landed together, invisible in
either one alone. `pz_planktonzilla` requires every part to match
`constants.CONSOLIDATED_COLUMNS`, which now includes `license` / `license_url`. The
**published** planktonzilla-17M predates those columns, so
`assert_consolidated_schema` rejected it as a base — and `add_license_columns` was only
ever called from `pz_update_planktonzilla`, never from the command that replaces it.

The documented migration was therefore broken end to end:

    pz_planktonzilla base=hub sources=[] sync_taxonomy=false   # -> Schema mismatch

and the deprecation warning on `pz_update_planktonzilla` pointed at that same failing
invocation.

**Resolved.** `ensure_license_columns` derives the pair from the `dataset` column when a
base lacks it, applied **before** the schema check and before any `select` —
`add_column` flattens an indices mapping, which on the full dataset would rewrite ~13.6M
rows for nothing. It is derivation, not invention (both values are a pure function of
the source), but it does change the published schema, so it logs a warning pointing at
`push_revision`. Pinned by two tests in `test_make_planktonzilla_splice.py` covering both
the pure-resync fast path and the splice path.

**Consequence worth knowing:** a base holding a source absent from `DATASET_LICENSES`
now fails during derivation rather than being carried over with a warning. That is
deliberate — a license cannot be guessed — but it means the carry-over of unregistered
sources only works on a base that already has the columns.

**Frozen-output risk: MEDIUM — schema, not values.** `ensure_license_columns` adds two columns
the published planktonzilla-17M does not have. It is derivation (both values are a pure
function of the `dataset` column), so no existing column changes, but a consumer pinned to the
published schema sees two new fields. The code logs a warning pointing at `push_revision` for
exactly this reason. → `HARDEN-01` if the published artifact is ever re-pushed from it.

## KI-25 — The no-splits fallback glob could not see a split layout, so two active sources could not be built

**Where:** `generate_planktonzilla.py` `import_and_redefine_source` and
`dataset_importer.py` `import_dataset` — the `if not data_files:` fallback in each.

**Was:** both fell back to a hard-coded depth-2 glob, `<imagefolder>/*/*[!._]*`, which matches
the flat `<class>/<image>` layout only. On a split layout that pattern matches the class
**directories**; `datasets.data_files.resolve_pattern` keeps only entries whose type is
`file`, so **zero files resolved** and the load died with:

    ValueError: Instruction "train" corresponds to no data!

Not a degraded read — a hard stop. Because of KI-16 the repo-root probe never matches, so this
fallback is the *only* branch `import_and_redefine_source` ever takes, and it alone decided
what every source loaded. Two **active** registry entries produce split layouts:

- **`lensless`** — `_prepare_imagefolder` renames `TRAIN_IMAGE`/`TEST_IMAGE` to `train`/`test`.
  Reproduced against the real bundled zip: the old glob raised; a correctly-depthed one reads
  5,000 + 1,400 images.
- **`zoolake`** — `_prepare_imagefolder` writes `train_split/`, `val_split/`, `test_split/`.
  None of those is in `split_aliases` (`train`, `validation`, `val`, `test`), so it also failed
  the *correctly rooted* probe inside `import_dataset`, one step earlier than lensless did.

This contradicted KI-24's claim that the registry "covers all 15 sources … so a from-scratch
build reproduces it": the registry *listed* 15, but the build path could execute 13.

**Resolved (2026-08-04).** Both fallbacks now call `resolve_imagefolder_glob`, which tries
class-folder depths shallowest-first (`IMAGEFOLDER_CLASS_DEPTHS = (1, 2)`) and returns the
first that yields files. Depth 1 is the pattern every flat source already used, so those
resolve **exactly** as before; only a layout that yields nothing at depth 1 — i.e. one that
raises today — falls through.

When **no** depth yields a file the resolver logs a warning and returns the depth-1 pattern
anyway, rather than raising. That is deliberate and was corrected during implementation: an
early raise read better, but it invented a failure mode for every caller that never resolves
the pattern against a real filesystem. Eleven Hydra tests in `test_gen_planktonzilla_hydra.py`
and `test_make_planktonzilla_hydra.py` monkeypatch `load_dataset` and build stub imagefolders
with no images; they went red immediately. An empty imagefolder must keep failing exactly
where and how it always did — this fix is for split layouts only.

**Why a depth ladder and not a recursive `**` glob.** `imagefolder` infers each label from the
file's parent directory and emits a `label` column only when the matched files sit at a
*uniform* depth. A recursive glob also matches any stray image at the imagefolder root, which
breaks that uniformity — the loader then silently drops `label` altogether and
`_taxonomy_row`'s `class_names[example["label"]]` raises `KeyError`. Measured on a flat tree
with one loose root image: recursive gave `n=10, cols=['image']`; the depth ladder gave
`n=9, cols=['image', 'label']`. A fixed depth cannot hit that failure mode. Pinned by five
tests in `tests/test_dataset_import_configs.py`, including the anti-recursion one.

**Frozen-output risk: none — verified, not asserted.** `n_splits` still comes from the
caller's single-split fallback and is still `1`, so `original_path` is still the last two
chunks. Confirmed on the real lensless archive: the ladder yields
`/ACTINOSPHAERIUM NUCLEOFILUM/act114.jpg`, the same shape as the published rows, with all 10
classes correctly inferred — the `train`/`test` level is transparent to label inference.
`tests/test_gen_planktonzilla_lensless_e2e.py` is now parametrized over both layouts and
asserts they produce identical rows.

**Consequence worth knowing.** Fixing this does *not* recover split provenance — see KI-16's
second bullet. Both sources now load, with their upstream split boundary still discarded.

---

*KI-11 resolved 2026-07-13. KI-17..KI-23 resolved 2026-08-01 during the `pz_planktonzilla`
consolidation. KI-25 resolved 2026-08-04. Those nine were archived here 2026-08-04, from a
full re-audit of every entry against the code as it stands. KI-8, KI-9, KI-10 and KI-13 were
resolved by the team's manual curation of 2026-12-12 (KI-33) and archived here the same day,
from a re-measurement of every row they name on the table before the curation and on the
table after it.*
