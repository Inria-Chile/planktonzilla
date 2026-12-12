"""
(c) Inria

Automated EXTERNAL-AUTHORITY verification of `planktonzilla_taxonomy.csv`, run as a test.

`planktonzilla/planktonzilla_dataset/utils/verify_taxonomy_ids.py` splits the verification in
two: a network stage that harvests WoRMS, NCBI Taxonomy and Wikidata into a committed snapshot,
and a pure comparison stage. Only the second runs here, so this suite is network-free like
every other committed test — it reads the CSV, the snapshot and the waiver file, and nothing
else. `test_report_path_makes_no_network_calls` proves that rather than asserting it.

Two kinds of test live here, and the distinction matters:

  * ENGINE tests build tiny synthetic CSV+snapshot pairs and assert the checker fires (and does
    not fire) where it should. They are what makes a green data-state test meaningful.
  * DATA-STATE tests run the checker over the real shipped table. The gate is "no UNWAIVED
    ERROR": the table is curated by hand by the project's taxonomists and is the source of
    truth, so a genuine defect found here is put to them and recorded in
    `utils/AUTHORITY_WAIVERS.json` with its justification rather than silently corrected by a
    script. Adding a waiver is a reviewed act; a NEW discrepancy — from a CSV edit or from an
    authority revising a name — arrives unwaived and turns this suite red.

    Until the team's manual curation of 2026-12-12 (KI-33) the table was treated as frozen, so
    every ERROR finding was recorded instead of corrected: 59 findings on 30 taxa, 19 of them
    genuine defects on 10 taxa and 40 expected differences between registers on the other 20.
    That curation removed 54 of the 59. What is waived now is the 18 findings it left or
    introduced, on 6 taxa, and `test_the_shipped_inventory_is_exactly_what_was_adjudicated`
    pins that state.

Refresh the snapshot with:
    python -m planktonzilla.planktonzilla_dataset.utils.verify_taxonomy_ids --refresh-snapshot
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=False,
)

import hashlib
import json
from collections import Counter

import pytest
import requests

from planktonzilla.planktonzilla_dataset.utils import verify_taxonomy_ids as vti

_CSV_PATH = root / "planktonzilla" / "planktonzilla_dataset" / "planktonzilla_taxonomy.csv"

_HEADER = (
    "Dataset,Raw_Labels,Kingdom,Phylum,Class,Order,Family,Genus,Species,"
    "proposed_label,plankton,living,root_class,qualifier,"
    "wikidata_ID,aphia_ID,NCBI_ID,BOLD_ID,ecotaxa_ID"
)


# ── Fixtures over the real shipped data ────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def rows():
    return vti.read_taxonomy(_CSV_PATH)


@pytest.fixture(scope="module")
def snapshot():
    return vti.load_snapshot()


@pytest.fixture(scope="module")
def waivers():
    return vti.load_waivers()


@pytest.fixture(scope="module")
def findings(rows, snapshot):
    return vti.crosscheck(rows, snapshot)


# ── Engine tests: synthetic CSV + snapshot, one check at a time ─────────────────────────────
def _write_case(tmp_path, csv_row: str, snap: dict):
    """Write a one-row CSV and a matching snapshot, and return the cross-check findings."""
    csv_path = tmp_path / "taxo.csv"
    csv_path.write_text(_HEADER + "\n" + csv_row + "\n", encoding="utf-8")
    snap_path = tmp_path / "snap.json"
    snap_path.write_text(json.dumps(snap), encoding="utf-8")
    return vti.crosscheck(vti.read_taxonomy(csv_path), vti.load_snapshot(snap_path))


def _worms(aphia, name, rank, chain, status="accepted", valid_name=None):
    return {
        aphia: {
            "aphia_id": aphia,
            "scientific_name": name,
            "rank": rank,
            "status": status,
            "unacceptreason": None,
            "valid_aphia_id": aphia,
            "valid_name": valid_name or name,
            "classification": chain,
        }
    }


CLEAN_CHAIN = [["Kingdom", "Animalia"], ["Phylum", "Cnidaria"], ["Class", "Hydrozoa"], ["Family", "Abylidae"]]
CLEAN_ROW = "ds,raw_lbl,animalia,cnidaria,hydrozoa,,abylidae,,,abylidae,True,True,living,full_body,,135336.0,,,"


def test_engine_clean_row_produces_no_findings(tmp_path):
    """A row whose lineage matches the register exactly is silent."""
    out = _write_case(tmp_path, CLEAN_ROW, {"worms": _worms("135336", "Abylidae", "Family", CLEAN_CHAIN)})
    assert out == [], f"expected silence, got {[f.check for f in out]}"


def test_engine_detects_lineage_contradiction(tmp_path):
    """A rank name absent from the register's chain is an ERROR — the id denotes another organism."""
    row = "ds,raw_lbl,animalia,mollusca,hydrozoa,,abylidae,,,abylidae,True,True,living,full_body,,135336.0,,,"
    out = _write_case(tmp_path, row, {"worms": _worms("135336", "Abylidae", "Family", CLEAN_CHAIN)})
    hits = [f for f in out if f.check == "worms_lineage_contradiction"]
    assert len(hits) == 1 and hits[0].severity == "ERROR"
    assert hits[0].csv_value == "Phylum=mollusca"


def test_engine_detects_rank_slot_drift(tmp_path):
    """A name the register knows, sitting in the wrong CSV rank column, is a WARN not an ERROR."""
    row = "ds,raw_lbl,animalia,cnidaria,,hydrozoa,abylidae,,,abylidae,True,True,living,full_body,,135336.0,,,"
    out = _write_case(tmp_path, row, {"worms": _worms("135336", "Abylidae", "Family", CLEAN_CHAIN)})
    hits = [f for f in out if f.check == "worms_rank_slot_drift"]
    assert len(hits) == 1 and hits[0].severity == "WARN"
    assert hits[0].csv_value == "Order=hydrozoa" and "class" in hits[0].authority_value


def test_engine_detects_unresolved_and_unaccepted_ids(tmp_path):
    """A dead AphiaID is an ERROR; a live-but-superseded one is a WARN carrying the current name."""
    missing = _write_case(tmp_path, CLEAN_ROW, {"worms": {}})
    assert [f.check for f in missing] == ["worms_id_unresolved"] and missing[0].severity == "ERROR"

    superseded = _write_case(
        tmp_path,
        CLEAN_ROW,
        {"worms": _worms("135336", "Abylidae", "Family", CLEAN_CHAIN, status="unaccepted", valid_name="Abylidae")},
    )
    hits = [f for f in superseded if f.check == "worms_status_not_accepted"]
    assert len(hits) == 1 and hits[0].severity == "WARN"


def test_engine_detects_name_mismatch(tmp_path):
    """A label the register does not know under that id is an ERROR."""
    row = "ds,raw_lbl,animalia,cnidaria,hydrozoa,,diphyidae,,,diphyidae,True,True,living,full_body,,135336.0,,,"
    out = _write_case(tmp_path, row, {"worms": _worms("135336", "Abylidae", "Family", CLEAN_CHAIN)})
    assert "worms_name_mismatch" in {f.check for f in out}


def test_engine_ncbi_higher_ranks_are_info_not_error(tmp_path):
    """NCBI lacks Chromista and Heterokontophyta by design, so their absence must not be an ERROR.

    Genus is different: the two registers share genus names, so a genus missing from an NCBI
    lineage is real evidence the taxid is the wrong organism.
    """
    row = (
        "ds,raw_lbl,chromista,heterokontophyta,bacillariophyceae,chaetocerotanae,chaetocerotaceae,chaetoceros,,"
        "chaetoceros,True,True,living,full_body,,,49237.0,,"
    )
    snap = {
        "ncbi": {
            "49237": {
                "tax_id": "49237",
                "scientific_name": "Chaetoceros",
                "rank": "genus",
                "lineage": [["superkingdom", "Eukaryota"], ["clade", "Sar"], ["class", "Bacillariophyceae"]],
                "other_names": [],
            }
        }
    }
    out = _write_case(tmp_path, row, snap)
    assert not [f for f in out if f.severity == "ERROR"], [f.check for f in out if f.severity == "ERROR"]
    assert {f.severity for f in out if f.csv_value.startswith("Kingdom=")} == {"INFO"}

    wrong_genus = row.replace(",chaetoceros,,chaetoceros,", ",thalassiosira,,thalassiosira,")
    out2 = _write_case(tmp_path, wrong_genus, snap)
    assert "ncbi_lineage_contradiction" in {f.check for f in out2 if f.severity == "ERROR"}


def test_engine_replays_the_wikidata_id_harvest(tmp_path):
    """The harvest filled the CSV's aphia/NCBI/BOLD ids from these Wikidata claims; an aphia or NCBI divergence must surface.

    A BOLD divergence does not surface: the checker loads only `aphia_ID`, `NCBI_ID` and `wikidata_ID` for a
    taxon, so the BOLD part of the replay never fires ("Coverage" in `utils/AUTHORITY_VERIFICATION.md`).

    Since the team's manual curation of 2026-12-12 (KI-33) an aphia or NCBI id may also have been entered by hand,
    and the check reads it the same way: a hand-entered id that differs from the Qcode's claim surfaces here too.
    """
    row = "ds,raw_lbl,animalia,cnidaria,hydrozoa,,abylidae,,,abylidae,True,True,living,full_body,Q3386609,999999.0,,,"
    snap = {
        "wikidata": {
            "Q3386609": {
                "qid": "Q3386609",
                "label_en": "Abylidae",
                "taxon_name": "Abylidae",
                "rank_qid": "Q35409",
                "rank": "family",
                "p850_worms": ["135336"],
                "p685_ncbi": [],
                "p3606_bold": [],
            }
        },
        "worms": _worms("999999", "Abylidae", "Family", CLEAN_CHAIN),
    }
    out = _write_case(tmp_path, row, snap)
    hits = [f for f in out if f.check == "wikidata_worms_claim_divergence"]
    assert len(hits) == 1 and hits[0].severity == "WARN"
    assert hits[0].csv_value == "999999" and hits[0].authority_value == "135336"


def test_engine_detects_cross_authority_disagreement(tmp_path):
    """Two registers naming different organisms for one row is the strongest wrong-id evidence."""
    row = "ds,raw_lbl,animalia,cnidaria,hydrozoa,,abylidae,,,abylidae,True,True,living,full_body,,135336.0,6656.0,,"
    snap = {
        "worms": _worms("135336", "Abylidae", "Family", CLEAN_CHAIN),
        "ncbi": {
            "6656": {
                "tax_id": "6656",
                "scientific_name": "Arthropoda",
                "rank": "phylum",
                "lineage": [["kingdom", "Metazoa"]],
                "other_names": [],
            }
        },
    }
    out = _write_case(tmp_path, row, snap)
    assert "authority_name_disagreement" in {f.check for f in out if f.severity == "ERROR"}


def test_engine_detects_identifier_reuse(tmp_path):
    """One authority identifier stamped on two distinct labels is a mapping defect (KI-13 shape)."""
    csv_path = tmp_path / "reuse.csv"
    rows = [
        "ds,a,animalia,cnidaria,hydrozoa,,abylidae,,,abylidae,True,True,living,full_body,,,418941.0,,",
        "ds,b,animalia,cnidaria,hydrozoa,,diphyidae,,,diphyidae,True,True,living,full_body,,,418941.0,,",
    ]
    csv_path.write_text(_HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    out = vti.crosscheck(vti.read_taxonomy(csv_path), {"ncbi": {}})
    hits = [f for f in out if f.check == "id_reused_across_taxa"]
    assert len(hits) == 1 and hits[0].csv_value == "abylidae;diphyidae"


def test_engine_normalizers():
    """The CSV/authority casing, `.0` id serialization and WoRMS parentheticals all normalize."""
    assert vti.norm_id("135336.0") == "135336" and vti.norm_id("") == "" and vti.norm_id("Q123") == "Q123"
    assert vti.norm_name("Abylopsis  tetragona") == "abylopsis tetragona"
    assert vti.norm_name("Calanus (Calanus) finmarchicus") == "calanus finmarchicus"
    assert vti.expected_label({"Genus": "Abylopsis", "Species": "tetragona"}) == "abylopsis tetragona"


# ── Snapshot integrity ─────────────────────────────────────────────────────────────────────
def test_snapshot_provenance_is_recorded(snapshot):
    """The snapshot must say what it was built from and when, or it cannot be audited."""
    provenance = snapshot["provenance"]
    for key in ("generated_utc", "tool", "taxonomy_csv_sha256", "taxonomy_csv_rows", "sources"):
        assert provenance.get(key), f"provenance is missing {key}"
    assert set(provenance["sources"]) == {"worms", "ncbi", "wikidata"}
    for source in provenance["sources"].values():
        assert source["endpoint"] and source["requested"] >= 0


def test_snapshot_matches_the_committed_csv(snapshot):
    """A snapshot harvested against a different CSV revision would verify the wrong table."""
    digest = hashlib.sha256(_CSV_PATH.read_bytes()).hexdigest()
    assert snapshot["provenance"]["taxonomy_csv_sha256"] == digest, (
        "authority_snapshot.json was harvested against a different planktonzilla_taxonomy.csv; re-run --refresh-snapshot"
    )


def test_snapshot_covers_every_populated_identifier(rows, snapshot):
    """Every id in the CSV is either resolved in the snapshot or recorded as unresolvable.

    Without this, dropping a record from the snapshot would silently skip its checks.
    """
    ids = vti.distinct_ids(rows)
    for column, authority in vti.ID_COL_AUTHORITY.items():
        resolved = set(snapshot[authority])
        unresolved = set(snapshot["provenance"]["sources"][authority]["unresolved"])
        uncovered = set(ids[column]) - resolved - unresolved
        assert not uncovered, f"{column}: {len(uncovered)} identifier(s) absent from the snapshot, e.g. {sorted(uncovered)[:5]}"


def test_report_path_makes_no_network_calls(rows, snapshot, monkeypatch):
    """The verification stage must be pure, so CI never depends on three external services."""

    def forbidden(*args, **kwargs):
        raise AssertionError("the report path attempted a network call")

    monkeypatch.setattr(requests.Session, "get", forbidden)
    monkeypatch.setattr(requests, "get", forbidden)
    assert vti.crosscheck(rows, snapshot) is not None


# ── Waiver hygiene ─────────────────────────────────────────────────────────────────────────
def test_every_waiver_is_justified(waivers):
    """A waiver without a reason is an undocumented defect; that is what this file exists against."""
    assert waivers, "AUTHORITY_WAIVERS.json is empty — expected the reviewed findings to be recorded there"
    for finding_id, entry in waivers.items():
        assert len(finding_id) == 12, f"{finding_id} is not a 12-char finding id"
        for key in ("check", "proposed_label", "reason"):
            assert entry.get(key), f"waiver {finding_id} is missing {key}"
        assert len(entry["reason"]) >= 25, f"waiver {finding_id} has a reason too short to be a justification"


def test_no_stale_waivers(findings, waivers):
    """A waiver matching nothing means the finding is gone and the waiver should be deleted."""
    _, _, stale = vti.apply_waivers(findings, waivers)
    assert not stale, f"{len(stale)} waiver(s) no longer match any finding: {stale}"


# ── The adjudicated state, pinned ──────────────────────────────────────────────────────────
def test_the_shipped_inventory_is_exactly_what_was_adjudicated(snapshot, findings, waivers):
    """Pins the measured state, so an unreviewed change in the number of findings of any check shows in a diff of this test.

    The gate below only sees UNWAIVED ERRORs. A CSV edit or a snapshot refresh that changes how
    many WARN or INFO findings a check raises passes it unnoticed; here it changes a literal, and
    whoever changes the literal has looked at the findings. Same purpose as the inventory pin of
    the other checker in `tests/test_taxonomy_label_consistency.py`.

    Every literal was measured on the table as the team's manual curation of 2026-12-12 (KI-33)
    left it, against the snapshot harvested that day. Before that curation the same measures
    read 2,331 findings (59 ERROR / 718 WARN / 1,554 INFO) and 59 waivers on 30 taxa
    (31 nomenclature_drift, 11 defect_wrong_identifier, 9 register_silence, 8 defect_csv_cell).
    """
    summary = vti.summarize(findings)
    assert summary["total"] == 1530
    assert summary["by_severity"] == {"ERROR": 18, "WARN": 205, "INFO": 1307}
    # One entry per line of the Results table in `utils/AUTHORITY_VERIFICATION.md`, in the order of that table.
    # Without it a change that moves findings from one check to another of the same severity would pass.
    assert summary["by_check"] == {
        "ERROR:wikidata_name_mismatch": 5,
        "ERROR:worms_lineage_contradiction": 5,
        "ERROR:ncbi_name_mismatch": 4,
        "ERROR:worms_name_mismatch": 4,
        "WARN:ncbi_rank_slot_drift": 81,
        "WARN:ncbi_lineage_contradiction": 67,
        "WARN:worms_status_not_accepted": 34,
        "WARN:id_reused_across_taxa": 9,
        "WARN:wikidata_ncbi_claim_divergence": 5,
        "WARN:wikidata_worms_claim_divergence": 4,
        "WARN:wikidata_rank_mismatch": 2,
        "WARN:authority_depth_disagreement": 1,
        "WARN:worms_id_coarser_than_label": 1,
        "WARN:worms_rank_slot_drift": 1,
        "INFO:ncbi_higher_rank_divergence": 1137,
        "INFO:wikidata_ncbi_claim_absent": 109,
        "INFO:wikidata_worms_claim_absent": 34,
        "INFO:worms_rank_outside_seven": 27,
    }

    # The waiver file holds the ERROR findings and nothing else (its `_comment` says so), so the
    # categories below describe all 18 of them.
    assert set(waivers) == {f.finding_id for f in findings if f.severity == "ERROR"}
    assert len(waivers) == 18
    assert Counter(entry["category"] for entry in waivers.values()) == {
        "association_label": 9,  # new category: 3 labels naming two organisms x 3 registers
        "defect_wrong_identifier": 5,  # the 5 on `echidnophaga`, a row the curation sheet omits (KI-34)
        "defect_csv_cell": 3,  # `tripos_muelleri_like` x 3 registers
        "nomenclature_drift": 1,  # `alciopini`
    }
    # The identities, not only the counts: the six taxa that still carry an ERROR, one category each.
    assert sorted({(entry["proposed_label"], entry["category"]) for entry in waivers.values()}) == [
        ("alciopini", "nomenclature_drift"),
        ("chaetoceros inter ciliate", "association_label"),
        ("chaetoceros inter. calothrix", "association_label"),
        ("climacodium crocosphaera", "association_label"),
        ("echidnophaga", "defect_wrong_identifier"),
        ("tripos_muelleri_like", "defect_csv_cell"),
    ]

    # The waiver file says which snapshot it was adjudicated against; that must be the committed one,
    # or a refreshed snapshot would be carrying an adjudication nobody made.
    header = json.loads(vti.DEFAULT_WAIVERS_PATH.read_text(encoding="utf-8"))
    assert header["snapshot_generated_utc"] == snapshot["provenance"]["generated_utc"]


# ── The gate ───────────────────────────────────────────────────────────────────────────────
def test_no_unwaived_errors(findings, waivers):
    """The CI gate: every ERROR-severity finding is either fixed or explicitly waived."""
    unwaived, _, _ = vti.apply_waivers(findings, waivers)
    errors = [f for f in unwaived if f.severity == "ERROR"]
    rendered = [f"{f.finding_id} {f.check} {f.proposed_label} csv={f.csv_value} authority={f.authority_value}" for f in errors]
    assert not errors, "unwaived ERROR findings:\n  " + "\n  ".join(rendered)
