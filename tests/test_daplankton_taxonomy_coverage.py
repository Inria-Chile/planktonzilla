"""
(c) Inria

Pin the ``daplankton`` block of ``planktonzilla_taxonomy.csv`` against the frozen
class-dir contract.

This exists for one reason: the taxonomy join is a SILENT LEFT JOIN. An image whose
``(dataset, Raw_Labels)`` pair has no CSV row does not fail the build — it gets null
taxonomy and null external IDs for every column, and the run carries on. The whole-source
coverage check in ``make_planktonzilla.check_taxonomy_csv`` is per-SOURCE and
non-blocking, so a source with 44 class dirs and 3 rows passes it; only
``log_lookup_coverage`` says anything, and only as a warning on the ``pz_planktonzilla``
path. One mistyped class name therefore costs a few thousand untaxonomised images with
nothing red anywhere.

So the Raw_Labels set is pinned byte-exactly against the class dirs recorded in
``tests/fixtures/daplankton/daplankton_class_dirs.tsv``, which came from enumerating the
real archive. Same guard, same shape, as ``test_frepj_taxonomy_coverage.py``.

The reuse tests below pin the other half of the contract. DAPlankton_SEA follows the
label scheme of SYKE-plankton_IFCB_2022 — its 31 classes are a strict subset of that
dataset's 50 — so those rows were written by reusing the syke taxonomy and IDs VERBATIM
rather than by looking them up a second time. That is not tidiness:
``test_forward_id_mapping_is_clean`` (tests/test_taxonomy_known_issues.py) fails if one
``proposed_label`` carries two different values in one of the four authority-ID columns
(``wikidata_ID``, ``aphia_ID``, ``NCBI_ID``, ``BOLD_ID``), or a value on some of its rows
and a blank on others, so an independent re-lookup that disagreed by one digit would
break the suite.

Status, 2026-12-12. The 44 rows were added on 2026-08-27. The team's manual curation of
2026-12-12 (KI-33) then edited the table by hand: it changed 37 of the 44 rows, and every
one of the 33 rows of other sources that this block copies. The tests pin the curated
block. 33 rows still reuse a row of another source: 32 are verbatim copies of it and one
has a pinned exception. The other 11 carry a label and IDs of their own, which are pinned
here. Two rows changed sides with the curation (``Levanderina_fissa`` and
``Cryptophyceae_Teleaulax``); the reason is given where each literal is defined. Wherever
the curation changed what a test asserts, a comment at the assertion says what changed.

Reads only committed files. No network.
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=False,
)

import csv
from pathlib import Path

from planktonzilla.dataset_import import daplankton_layout as dl
from planktonzilla.planktonzilla_dataset import constants

DATASET = "daplankton"
CLASS_DIRS_TSV = Path(__file__).parent / "fixtures" / "daplankton" / "daplankton_class_dirs.tsv"

# The four DAPlankton class dirs whose name differs from the syke Raw_Labels of the same
# class: DAPlankton writes an underscore where SYKE writes a hyphen. Spelled out rather than
# derived, so a silent re-spelling upstream shows up here as a failure and not as a rule
# quietly matching something new.
#
# Three of the four still reuse the row they name. Cryptophyceae_Teleaulax does not, since the
# team's manual curation of 2026-12-12 (KI-33): it is in _RESOLVED below, with the reason.
# It stays in this table because the correspondence of the two NAMES still holds, and
# test_the_sea_classes_are_a_subset_of_syke_ifcb_2022 needs it.
_SEA_TO_SYKE = {
    "Cryptophyceae_Teleaulax": "Cryptophyceae-Teleaulax",
    "Dolichospermum_Anabaenopsis": "Dolichospermum-Anabaenopsis",
    "Dolichospermum_Anabaenopsis_coiled": "Dolichospermum-Anabaenopsis-coiled",
    "Snowella_Woronichinia": "Snowella-Woronichinia",
}

# LAB classes that reuse a row already in the file rather than a fresh lookup.
#
# There were four of them. The fourth, Levanderina_fissa, was the interesting one: WoRMS and
# NCBI give Levanderina fissa no family, so the file's contiguous-prefix rule stopped it at
# class, which made its proposed_label `dinophyceae`, a label the file already carried. It
# therefore had to reuse THAT row's IDs, or one label would have ended up with two id sets.
# The curation set the rule aside for this row: it is now the species `levanderina fissa`,
# with Order and Family left blank above the genus (one of the rank gaps of KI-36) and with
# IDs of its own, and `syke_ifcb_2022/Dinophyceae` is no longer its source. It moved to
# _RESOLVED.
_LAB_REUSE = {
    "Diatoma_tenuis": ("zoocamnet", "Diatoma tenuis"),
    "Melosira_arctica": ("syke_ifcb_2022", "Melosira_arctica"),
    "Peridiniella_catenata": ("syke_ifcb_2022", "Peridiniella_catenata_chain"),
}

# The reused rows that are no longer verbatim copies of their source: label -> {column: (the
# DAPlankton value, the source's value)}. The comparison is exact, so every other reused row is
# still asserted verbatim: a divergence that is not listed here turns
# test_reused_rows_are_verbatim_copies_of_their_source red, and so does a listed one that has
# gone away.
#
# One entry. Both rows said `full_body` until the curation gave the SOURCE row the new
# qualifier `chain` and left the qualifier of the DAPlankton row as it was. (SYKE has a second
# row for the species, `Peridiniella_catenata_single`. It is `full_body`, and the DAPlankton
# row still equals it in every column.)
_REUSE_EXCEPTIONS = {
    "Peridiniella_catenata": {"qualifier": ("full_body", "chain")},
}

# The rows that carry a label and IDs of their own. They are pinned here instead of being
# checked against a source row: label -> (proposed_label, wikidata_ID, aphia_ID, NCBI_ID).
# BOLD_ID and ecotaxa_ID are blank on all eleven, which
# test_resolved_rows_leave_unconfirmed_ids_blank_rather_than_guessed asserts.
#
# Nine are the taxa that had no row anywhere in the file when the block was written. They were
# resolved against WoRMS, NCBI, Wikidata (exact P225) and BOLD on 2026-08-27. A blank ID meant
# that the authority could not confirm one, which is the correct outcome rather than a gap to
# fill later.
#
# The curation changed this list in three places. (Before it the list held only the nine names;
# of their values below, the tests further down pinned only the label of Kryptoperidium_foliaceum
# and the blank AphiaID of Rhinomonas_nottbecki.)
#   * Kryptoperidium_foliaceum, one of the nine, was moved to another species and carries that
#     species' IDs: see test_source_spelling_is_kept_in_raw_labels_even_where_it_is_wrong.
#   * Levanderina_fissa came over from _LAB_REUSE: see there.
#   * Cryptophyceae_Teleaulax came over from the sea rows, and here it is the SOURCE that moved.
#     The curation took `syke_ifcb_2022/Cryptophyceae-Teleaulax` from the genus to the class
#     (`cryptophyceae`, with the IDs of the class) and left this row at the genus, with the IDs
#     of the genus, which it had copied from that row. The two spellings of one source class
#     therefore publish two different taxa. That is an open known issue (KI-37), pinned from the
#     other side in tests/test_taxonomy_known_issues.py. Until the taxonomists settle it, this
#     row is a copy of nothing, so its values are pinned here.
_RESOLVED = {
    "Apocalathium_malmogiense": ("apocalathium malmogiense", "", "1380043.0", "3098606.0"),
    "Chrysotila_roscoffensis": ("chrysotila roscoffensis", "Q68398131", "1327470.0", "418908.0"),
    "Cryptophyceae_Teleaulax": ("teleaulax", "Q23070355", "106285.0", "77930.0"),
    "Gymnodinium_corollarium": ("gymnodinium corollarium", "Q68454893", "623645.0", "614669.0"),
    "Kryptoperidium_foliaceum": ("kryptoperidinium triquetrum", "Q68466630", "1346683.0", "66468.0"),
    "Levanderina_fissa": ("levanderina fissa", "Q68409106", "840689.0", "1573495.0"),
    "Nephroselmis_pyriformis": ("nephroselmis pyriformis", "Q69727928", "134541.0", "156128.0"),
    "Rhinomonas_nottbecki": ("rhinomonas nottbeckii", "Q68393149", "", "1326783.0"),
    "Rhodomonas_salina": ("rhodomonas salina", "Q21308196", "106316.0", "3034.0"),
    "Teleaulax_acuta": ("teleaulax acuta", "Q23055863", "106305.0", "195071.0"),
    "Tetraselmis_sp": ("tetraselmis", "Q7706731", "134526.0", "3164.0"),
}
_RESOLVED_COLS = ("proposed_label", "wikidata_ID", "aphia_ID", "NCBI_ID")

_ID_COLS = ("wikidata_ID", "aphia_ID", "NCBI_ID", "BOLD_ID", "ecotaxa_ID")
_TAXONOMY_COLS = ("Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species", "proposed_label")
# What a reused row has to share with its source: everything but the two key columns.
_REUSED_COLS = (*_TAXONOMY_COLS, *_ID_COLS, "plankton", "living", "root_class", "qualifier")

# The other columns of the two rows that came over with the curation: the seven rank cells
# (_TAXONOMY_COLS without the label), the two flags and the qualifier. Until then each row was
# compared with its source row in every column; these are pinned so that the move left none of
# them unasserted. (The nine resolved on 2026-08-27 never had a source row; of these columns, this
# file pins only the genus and species of Kryptoperidium_foliaceum for them.)
_MOVED_COLS = (*_TAXONOMY_COLS[:-1], "plankton", "living", "root_class", "qualifier")
_MOVED = {
    "Cryptophyceae_Teleaulax": (
        "chromista",
        "cryptophyta",
        "cryptophyceae",
        "pyrenomonadales",
        "geminigeraceae",
        "teleaulax",
        "",
        "True",
        "True",
        "living",
        "full_body",
    ),
    # Order and Family blank above the genus: one of the rank gaps of KI-36.
    "Levanderina_fissa": (
        "chromista",
        "myzozoa",
        "dinophyceae",
        "",
        "",
        "levanderina",
        "fissa",
        "True",
        "True",
        "living",
        "full_body",
    ),
}


def _read_csv_rows():
    with constants.DEFAULT_TAXONOMY_CSV_FILENAME.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _rows_by_key():
    return {(row["Dataset"], row["Raw_Labels"]): row for row in _read_csv_rows()}


def _daplankton_rows():
    return [row for row in _read_csv_rows() if row["Dataset"] == DATASET]


def _frozen_class_dirs():
    return [line.split("\t")[0] for line in CLASS_DIRS_TSV.read_text().splitlines()[1:]]


def test_coverage_matches_the_frozen_class_dirs():
    """The Raw_Labels set IS the class-dir set: byte-exact, 44, no duplicates.

    This is the guard against the silent left join. Set equality in BOTH directions
    matters — a missing label means untaxonomised images, an extra one means a row that
    will never match anything and quietly rots.
    """
    class_dirs = _frozen_class_dirs()
    assert len(class_dirs) == dl.N_CLASS_DIRS == 44

    raw_labels = [row["Raw_Labels"] for row in _daplankton_rows()]

    assert len(raw_labels) == len(set(raw_labels)), "duplicate daplankton Raw_Labels"
    assert len(raw_labels) == 44
    assert set(raw_labels) == set(class_dirs)


def test_every_row_is_accounted_for_as_reused_or_resolved():
    """Each of the 44 rows is one or the other — no third, undocumented category.

    The counts were 9 resolved, 4 LAB reuses and 31 sea reuses. The team's manual curation
    of 2026-12-12 (KI-33) moved one LAB row and one sea row over to the resolved rows, which
    makes them 11, 3 and 30. The reason for each move is given at ``_LAB_REUSE`` and at
    ``_RESOLVED``.
    """
    labels = {row["Raw_Labels"] for row in _daplankton_rows()}
    sea_or_lab_reuse = (labels - set(_RESOLVED)) - set(_LAB_REUSE)

    assert set(_RESOLVED) <= labels
    assert set(_LAB_REUSE) <= labels
    # Changed by the curation: 11 resolved rows and 3 LAB reuses, where there were 9 and 4. No row is both.
    assert (len(_RESOLVED), len(_LAB_REUSE)) == (11, 3)
    assert not set(_RESOLVED) & set(_LAB_REUSE)
    # Whatever is left reuses a syke_ifcb_2022 row under its own name or the hyphen variant.
    # Changed by the curation: 30 rows, where there were 31. The one that left is the hyphen
    # variant Cryptophyceae_Teleaulax; the other three hyphen variants are still here.
    assert len(sea_or_lab_reuse) == 30
    assert set(_SEA_TO_SYKE) - sea_or_lab_reuse == {"Cryptophyceae_Teleaulax"}
    # A pinned exception belongs to a row that is still reused, never to a resolved one.
    assert set(_REUSE_EXCEPTIONS) <= labels - set(_RESOLVED)


def test_reused_rows_are_verbatim_copies_of_their_source():
    """Taxonomy and IDs are copied, never re-derived — a one-digit drift would fail the suite.

    The team's manual curation of 2026-12-12 (KI-33) changed every one of the 33 reused rows
    and every one of the 33 rows they copy, and on 32 of those pairs it made the same change
    to both, so 32 rows are still verbatim copies. The 33rd is pinned in
    ``_REUSE_EXCEPTIONS``. The divergences found are compared with that table as a whole, so
    a new one turns this red, and so does a pinned one that is no longer there.
    """
    by_key = _rows_by_key()

    reused = [row for row in _daplankton_rows() if row["Raw_Labels"] not in _RESOLVED]
    # Changed by the curation: 33 reused rows, where there were 35 (see the test above).
    assert len(reused) == 33

    divergences = {}
    for row in reused:
        label = row["Raw_Labels"]
        source_key = _LAB_REUSE.get(label) or ("syke_ifcb_2022", _SEA_TO_SYKE.get(label, label))
        source = by_key.get(source_key)
        assert source is not None, f"«{label}» claims to reuse {source_key}, which is not in the CSV"

        differing = {column: (row[column], source[column]) for column in _REUSED_COLS if row[column] != source[column]}
        if differing:
            divergences[label] = differing

    # Changed by the curation: this was "no divergence at all". It is now "exactly the pinned ones", each given
    # as {column: (the DAPlankton value, the source's value)}.
    assert divergences == _REUSE_EXCEPTIONS


def test_resolved_rows_carry_the_label_and_ids_pinned_for_them():
    """A resolved row has no source row to be checked against, so its label and IDs are pinned.

    New with the team's manual curation of 2026-12-12 (KI-33). Until then only a few cells of
    the resolved rows were pinned (their BOLD and EcoTaxa cells and one blank AphiaID in
    ``test_resolved_rows_leave_unconfirmed_ids_blank_rather_than_guessed``, the genus and label
    of ``Kryptoperidium_foliaceum`` in the last test of this file), and the curation showed
    what that leaves open: it rewrote three IDs of that row along with its label, and it
    turned two reused rows into rows with values of their own. The blanks are part of the pin
    (``Apocalathium_malmogiense`` has no Wikidata id, ``Rhinomonas_nottbecki`` no AphiaID), so
    filling one in turns this red as surely as changing a value does.

    Those two rows had every column compared with a source row until the curation, so their
    other columns (lineage, flags and qualifier) are pinned as well, in ``_MOVED``.
    """
    rows = {row["Raw_Labels"]: row for row in _daplankton_rows()}

    found = {label: tuple(rows[label][column] for column in _RESOLVED_COLS) for label in _RESOLVED}
    assert found == _RESOLVED

    moved = {label: tuple(rows[label][column] for column in _MOVED_COLS) for label in _MOVED}
    assert moved == _MOVED


def test_the_sea_classes_are_a_subset_of_syke_ifcb_2022():
    """The documented relationship, asserted rather than trusted.

    DAPlankton_SEA follows SYKE-plankton_IFCB_2022's label scheme, which is WHY its rows
    can be reused. If a re-release added a sea class SYKE does not have, that reuse would
    stop being valid and this fails before a wrong row is copied.

    This is a relationship between NAMES, and the team's manual curation of 2026-12-12
    (KI-33) did not touch it: each of the 31 sea classes still has its syke counterpart.
    Whether the two rows still carry the same taxon is what the verbatim test checks. For
    30 of the 31 they do; for ``Cryptophyceae_Teleaulax`` they no longer do (see
    ``_RESOLVED``).
    """
    by_key = _rows_by_key()
    sea_classes = {
        row["class_dir"] for row in csv.DictReader(CLASS_DIRS_TSV.open(newline=""), delimiter="\t") if row["in_sea"] == "1"
    }

    assert len(sea_classes) == dl.N_SEA_CLASSES == 31
    for label in sorted(sea_classes):
        syke_label = _SEA_TO_SYKE.get(label, label)
        assert ("syke_ifcb_2022", syke_label) in by_key, f"sea class «{label}» has no syke_ifcb_2022 counterpart"


def test_every_row_has_a_proposed_label():
    """A null proposed_label would give those images no usable label at all."""
    empty = [row["Raw_Labels"] for row in _daplankton_rows() if not (row["proposed_label"] or "").strip()]
    assert empty == []


def test_resolved_rows_leave_unconfirmed_ids_blank_rather_than_guessed():
    """Blank is the correct answer when an authority could not confirm an ID.

    Pinned because the tempting "fix" is to fill these in from a plausible-looking search
    hit. Two such values were caught during resolution: EcoTaxa ids that came from a
    different id space than the one this column uses. At the time, a wrong value in any of
    the five ID columns broke test_forward_id_mapping_is_clean the moment the same taxon
    appeared under another source, and a blank never did. Since the team's manual curation
    of 2026-12-12 (KI-33) that test reads only the four authority-ID columns (``wikidata_ID``,
    ``aphia_ID``, ``NCBI_ID``, ``BOLD_ID``; ``ecotaxa_ID`` left it with KI-35), and on those
    it is stricter: a blank breaks it too if another row of the same label has the ID filled
    in, so a blank must now be blank on every row of its label. A wrong EcoTaxa id, like the
    two above, is no longer caught there. On this block the last assertion below catches it,
    since it pins ``ecotaxa_ID`` blank on every row.

    What the curation changed in the claims below is said at each of them. In short: the
    BOLD and AphiaID blanks are as they were, and the one EcoTaxa id that resolution had
    kept is gone, together with every other EcoTaxa id of the block.
    """
    rows = {row["Raw_Labels"]: row for row in _daplankton_rows()}

    # BOLD was unreachable for every taxon resolved on 2026-08-27 (Cloudflare 403 on every endpoint), and the
    # curation left those nine cells blank. The two rows that joined _RESOLVED with the curation are blank as
    # well, for a different reason: Levanderina_fissa no longer carries the BOLD id of the `dinophyceae` row it
    # used to copy (317011.0), and the curation removed 99300.0 from Cryptophyceae_Teleaulax.
    assert all(rows[label]["BOLD_ID"] == "" for label in _RESOLVED)
    # WoRMS holds no record for Rhinomonas nottbeckii under any spelling. Unchanged by the curation.
    assert rows["Rhinomonas_nottbecki"]["aphia_ID"] == ""
    # Changed by the curation. Apocalathium malmogiense was the only resolved taxon with a species-level EcoTaxa
    # node that round-trips to its own AphiaID, and carried its id (58496); the rest were blank rather than
    # coarsened to a clade id. The curation emptied `ecotaxa_ID` on every row of the block (26 of the 44 had a
    # value), 58496 included: the column no longer holds the legacy crosswalk on the rows the curation went
    # through (KI-35). So the pin is no longer "58496 and eight blanks" but "blank on all 44 rows".
    assert len(rows) == 44
    assert all(row["ecotaxa_ID"] == "" for row in rows.values())


def test_source_spelling_is_kept_in_raw_labels_even_where_it_is_wrong():
    """Raw_Labels is a join key against the image folders, not a place to correct names.

    DAPlankton ships ``Kryptoperidium_foliaceum`` — the accepted genus is
    *Kryptoperidinium*, so the archive's own dir name drops the ``-in-``. The label keeps
    the source's spelling (it has to match the folder) while the taxonomy columns carry
    the accepted one. Verified against the real archive listing on 2026-08-27.

    The team's manual curation of 2026-12-12 (KI-33) went further than the spelling of the
    genus: it changed the species. The row was ``kryptoperidinium foliaceum`` and is now
    ``kryptoperidinium triquetrum``, with AphiaID 1346683, which
    ``utils/authority_snapshot.json`` records as the accepted species *Kryptoperidinium
    triquetrum*. The snapshot holds no record of *Kryptoperidinium foliaceum* (the AphiaID
    the row used to carry is on no row any more), so it does not say how the two names
    relate, and neither does this test. The folder name is what it was, which is the point
    of the test: it now differs from the taxonomy columns in the species as well as in the
    spelling of the genus.
    """
    rows = {r["Raw_Labels"]: r for r in _daplankton_rows()}
    row = rows["Kryptoperidium_foliaceum"]

    assert row["Genus"] == "kryptoperidinium"
    # Changed by the curation: the species was `foliaceum` and the label `kryptoperidinium foliaceum`.
    assert row["Species"] == "triquetrum"
    assert row["proposed_label"] == "kryptoperidinium triquetrum"
    assert "Kryptoperidium_foliaceum" in _frozen_class_dirs()

    # New with the curation: the sea class Heterocapsa_triquetra publishes this label too. (The curation moved
    # `syke_ifcb_2022/Heterocapsa_triquetra`, which that row copies, to the same species; the snapshot's NCBI
    # record 66468, the one both rows carry, lists "Heterocapsa triquetra" among the other names of
    # Kryptoperidinium triquetrum.) Two of the 44 class dirs, a field class and a lab culture, therefore share
    # one label and one set of IDs. Pinned so that giving them two labels again shows up here.
    assert sorted(label for label, r in rows.items() if r["proposed_label"] == row["proposed_label"]) == [
        "Heterocapsa_triquetra",
        "Kryptoperidium_foliaceum",
    ]
