"""
(c) Inria

Tests of ``pz_worms_lineage``: lineages re-derived from WoRMS and EcoTaxa, and the report of how
far a taxonomy table agrees with them.

Everything runs offline. WoRMS and EcoTaxa are a stub that answers from
``tests/data/worms_lineage``: trimmed copies of what the two services returned on 2026-12-27 for
a few taxa chosen for what they exercise (ranks between the seven, a subgenus, a subspecies, a
placeholder order, an unaccepted name, homonyms, a misspelt label, a morphological EcoTaxa entry,
an EcoTaxa id of another id space). ``conftest.py`` fails any test that opens a real connection.
"""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest
import requests

from planktonzilla.planktonzilla_dataset.utils import worms_lineage as wl

DATA = Path(__file__).parent / "data" / "worms_lineage"
WORMS = json.loads((DATA / "worms_answers.json").read_text(encoding="utf-8"))
ECOTAXA = json.loads((DATA / "ecotaxa_answers.json").read_text(encoding="utf-8"))
THREE_ROWS = DATA / "three_rows.csv"

TABLE_HEADER = (
    "Dataset",
    "Raw_Labels",
    *wl.TAXONOMY_RANKS,
    "proposed_label",
    "plankton",
    "living",
    "root_class",
    "qualifier",
    "wikidata_ID",
    "aphia_ID",
    "NCBI_ID",
    "BOLD_ID",
    "ecotaxa_ID",
)

ABYLOPSIS = "animalia>cnidaria>hydrozoa>siphonophorae>abylidae>abylopsis>tetragona"
HETEROCAPSA = "chromista>myzozoa>dinophyceae>peridiniales>heterocapsaceae>heterocapsa>triquetra"
KRYPTOPERIDINIUM = "chromista>myzozoa>dinophyceae>peridiniales>peridiniaceae>kryptoperidinium>triquetrum"
PLEUROMAMMA = "animalia>arthropoda>copepoda>calanoida>metridinidae>pleuromamma>abdominalis"
OITHONA = "animalia>arthropoda>copepoda>cyclopoida>oithonidae>oithona>"
DIATOM_CTENOPHORA = "chromista>heterokontophyta>bacillariophyceae>fragilariales>fragilariaceae>ctenophora>"


# ── Doubles ────────────────────────────────────────────────────────────────────────────────
class Answer:
    """What the tool reads of an HTTP response."""

    def __init__(self, status_code: int, document: object = None) -> None:
        self.status_code = status_code
        self._document = document

    def json(self) -> object:
        return self._document


class StubServices:
    """Stands for WoRMS and EcoTaxa: answers their endpoints as they do, and keeps the requests."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, object, object]] = []

    def get(self, url: str, params: object = None, timeout: object = None) -> Answer:
        self.requests.append((url, params, timeout))
        endpoint = url.rsplit("/", 1)[-1]
        if endpoint == "AphiaRecordsByAphiaIDs":
            # A null in the place of an unknown id; no content when no id is known.
            records = [WORMS["records"].get(str(aphia_id)) for key, aphia_id in params if key == "aphiaids[]"]
            return Answer(200, records) if any(records) else Answer(204)
        if "/AphiaClassificationByAphiaID/" in url:
            chain = WORMS["classifications"].get(endpoint)
            return Answer(200, chain) if chain else Answer(204)
        if endpoint == "AphiaRecordsByMatchNames":
            # One list of candidates per name, in the order asked; no content when nothing matches.
            candidates = [
                [{**WORMS["records"][str(aphia_id)], "match_type": kind} for aphia_id, kind in WORMS["matches"].get(name, [])]
                for key, name in params
                if key == "scientificnames[]"
            ]
            return Answer(200, candidates) if any(candidates) else Answer(204)
        if url.endswith("/taxon_set/query"):
            # EcoTaxa leaves out the ids it does not know.
            asked = params["ids"].split(",")
            return Answer(200, [ECOTAXA["taxa"][taxon_id] for taxon_id in asked if taxon_id in ECOTAXA["taxa"]])
        raise AssertionError(f"the tool asked for something it has no use for: {url}")

    def asked(self, endpoint: str) -> list[object]:
        """The parameters of the requests sent to one endpoint."""
        return [params for url, params, _ in self.requests if url.endswith(endpoint)]


class Failing:
    """A service that fails a number of times before it answers."""

    def __init__(self, failures: list[object]) -> None:
        self.failures = list(failures)
        self.services = StubServices()
        self.calls = 0

    def get(self, url: str, params: object = None, timeout: object = None) -> Answer:
        self.calls += 1
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return Answer(failure)
        return self.services.get(url, params=params, timeout=timeout)


class Clock:
    """Stands for the ``time`` module inside the tool: no test waits, and the pauses are kept."""

    def __init__(self) -> None:
        self.now = 0.0
        self.pauses: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.pauses.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(wl, "time", clock)
    return clock


# ── Helpers ────────────────────────────────────────────────────────────────────────────────
def table_row(label: str, lineage: str = "", proposed: str = "", aphia: str = "", ecotaxa: str = "") -> dict[str, str]:
    """A row of a taxonomy table; ``lineage`` is the seven ranks joined by ``>``, as the report writes them."""
    cells = dict.fromkeys(TABLE_HEADER, "")
    cells.update(zip(wl.TAXONOMY_RANKS, lineage.split(">") if lineage else [""] * 7, strict=True))
    # The table stores AphiaIDs as floats written out (KI-12).
    return cells | {
        "Dataset": "zooscan",
        "Raw_Labels": label,
        "proposed_label": proposed,
        "aphia_ID": f"{aphia}.0" if aphia else "",
        "ecotaxa_ID": ecotaxa,
    }


def write_table(path: Path, *rows: dict[str, str]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLE_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def compare(tmp_path: Path, *rows: dict[str, str]) -> list[dict[str, str]]:
    """Harvest a small table from the stub and compare it: the whole pipeline, offline."""
    table = write_table(tmp_path / "table.csv", *rows)
    return wl.rederive(wl.read_table(table), wl.build_snapshot(table, StubServices()))


def lineage_of(aphia_id: int) -> dict[str, str | None]:
    return wl.seven_ranks(wl.classification(aphia_id, StubServices()))


def section(printed: str, heading: str) -> list[str]:
    """The lines the command prints under one of its headings."""
    blocks = [block.splitlines() for block in printed.split("\n\n")]
    (lines,) = [block[1:] for block in blocks if block and block[0].startswith(heading)]
    return lines


# ── The classification chain and its reduction to seven ranks ──────────────────────────────
def test_a_classification_comes_back_as_a_chain_from_the_root_to_the_taxon() -> None:
    """Guards against a chain that drops a rank of WoRMS or comes out leaf first."""
    chain = wl.classification(135403, StubServices())

    assert [rank for rank, _ in chain] == [
        "Superdomain",
        "Kingdom",
        "Phylum",
        "Subphylum",
        "Class",
        "Subclass",
        "Order",
        "Suborder",
        "Family",
        "Subfamily",
        "Genus",
        "Species",
    ]
    assert chain[0] == ("Superdomain", "Biota")
    assert chain[-1] == ("Species", "Abylopsis tetragona")


def test_the_ranks_worms_inserts_between_the_seven_are_dropped() -> None:
    """Guards against a subphylum, subclass, suborder or subfamily landing in one of the seven columns."""
    assert wl.format_lineage(lineage_of(135403)) == ABYLOPSIS


def test_the_species_column_holds_the_epithet_only_and_names_are_lower_case() -> None:
    """Guards against a binomial in the Species column, which the table never has."""
    ranks = lineage_of(135403)

    assert ranks["Genus"] == "abylopsis"
    assert ranks["Species"] == "tetragona"


def test_a_subgenus_is_neither_a_genus_nor_part_of_the_epithet() -> None:
    """Guards against 'Helix (Cornu) aspersa' giving the genus 'helix (cornu)' or the epithet '(cornu) aspersa'."""
    ranks = lineage_of(1306482)

    assert ranks["Genus"] == "helix"
    assert ranks["Species"] == "aspersa"


def test_a_subspecies_is_reported_at_its_species() -> None:
    """Guards against a trinomial in the Species column, or a subspecies read as the deepest rank."""
    ranks = lineage_of(596242)

    assert wl.format_lineage(ranks) == PLEUROMAMMA
    assert wl.deepest_valid_rank(ranks) == ("Species", "pleuromamma abdominalis")


def test_a_placeholder_rank_is_written_as_the_taxon_it_stands_under() -> None:
    """Guards against 'chaetocerotanae incertae sedis' in a column where the table has 'chaetocerotanae'."""
    assert lineage_of(148985)["Order"] == "chaetocerotanae"


def test_a_taxon_between_two_of_the_seven_ranks_stops_at_the_rank_above_it() -> None:
    """Guards against a subphylum being filed as a class, or as its own deepest rank."""
    ranks = lineage_of(1066)

    assert wl.format_lineage(ranks) == "animalia>arthropoda>>>>>"
    assert wl.deepest_valid_rank(ranks) == ("Phylum", "arthropoda")


def test_a_rank_worms_does_not_have_stays_empty() -> None:
    """Guards against a missing order or family being filled from a neighbouring rank."""
    ranks = lineage_of(956065)

    assert ranks["Order"] is None
    assert ranks["Family"] is None
    assert ranks["Genus"] == "ctenophora"


def test_the_botanical_name_of_a_rank_counts_as_that_rank() -> None:
    """Guards against algae losing their phylum because WoRMS calls it 'Phylum (Division)'."""
    ranks = wl.seven_ranks([("Kingdom", "Plantae"), ("Phylum (Division)", "Chlorophyta"), ("Class", "Ulvophyceae")])

    assert ranks["Phylum"] == "chlorophyta"


def test_a_species_without_a_genus_above_it_still_names_its_genus() -> None:
    """Guards against a species filed straight under a family losing the genus its label needs."""
    ranks = wl.seven_ranks([("Kingdom", "Chromista"), ("Family", "Ceratiaceae"), ("Species", "Tripos fusus")])

    assert (ranks["Genus"], ranks["Species"]) == ("tripos", "fusus")


def test_an_aphia_id_worms_does_not_know_has_no_classification() -> None:
    """Guards against 'no content' being read as an empty lineage of a known taxon."""
    assert wl.classification(1999999, StubServices()) is None


# ── The deepest valid rank ─────────────────────────────────────────────────────────────────
def test_the_deepest_rank_is_found_past_a_gap() -> None:
    """Guards against the search stopping at the first empty rank, which would turn a genus into a class."""
    ranks = wl.table_ranks(table_row("Ctenophora", lineage="chromista>heterokontophyta>bacillariophyceae>>>ctenophora>"))

    assert wl.deepest_valid_rank(ranks) == ("Genus", "ctenophora")


def test_the_label_of_a_species_is_the_binomial() -> None:
    """Guards against a species labelled by its epithet alone."""
    assert wl.deepest_valid_rank(wl.table_ranks(table_row("x", lineage=ABYLOPSIS))) == ("Species", "abylopsis tetragona")


def test_a_row_without_any_rank_has_no_deepest_rank() -> None:
    """Guards against a detritus row being given a label by the rule."""
    assert wl.deepest_valid_rank(wl.table_ranks(table_row("detritus"))) == ("", "")


def test_the_report_says_whether_the_proposed_label_is_the_deepest_rank_of_the_row(tmp_path: Path) -> None:
    """Guards against a label at another rank than the deepest passing unnoticed."""
    deepest, coarser, none = compare(
        tmp_path,
        table_row("Oithona", lineage=OITHONA, proposed="oithona"),
        table_row("Oithona", lineage=OITHONA, proposed="copepoda"),
        table_row("detritus", proposed="detritus"),
    )

    assert (deepest["table_label"], deepest["label_is_deepest"]) == ("oithona", "yes")
    assert coarser["label_is_deepest"] == "no"
    assert none["label_is_deepest"] == ""


# ── Agreement and disagreement by AphiaID ──────────────────────────────────────────────────
def test_a_row_that_holds_the_lineage_of_its_aphia_id_agrees_on_every_rank(tmp_path: Path) -> None:
    """Guards against false alarms: the table writes '135403.0' and lower case, WoRMS neither."""
    (row,) = compare(tmp_path, table_row("x", lineage=ABYLOPSIS, proposed="abylopsis tetragona", aphia="135403"))

    assert row["aphia_lookup"] == "found"
    assert row["aphia_lineage"] == ABYLOPSIS
    assert row["aphia_differs"] == ""
    assert row["aphia_label"] == "abylopsis tetragona"


def test_every_kind_of_difference_is_named_at_its_rank(tmp_path: Path) -> None:
    """Guards against a comparison that only says 'differs', or that mixes up which side lacks a rank."""
    table = "animalia>arthropoda>hexanauplia>>oithonidae>oithona>similis"
    (row,) = compare(tmp_path, table_row("Oithona", lineage=table, proposed="oithona similis", aphia="106485"))

    assert row["aphia_lineage"] == OITHONA
    assert row["aphia_differs"] == "Class:different;Order:not_in_table;Species:only_in_table"


def test_an_aphia_id_worms_does_not_know_is_reported_as_such_and_not_compared(tmp_path: Path) -> None:
    """Guards against an id WoRMS has dropped being counted as agreeing, or as differing on every rank."""
    table = write_table(
        tmp_path / "table.csv", table_row("x", lineage=ABYLOPSIS, proposed="abylopsis tetragona", aphia="1999999")
    )
    snapshot = wl.build_snapshot(table, StubServices())
    report = wl.rederive(wl.read_table(table), snapshot)

    assert snapshot["worms"]["1999999"] is None
    assert report[0]["aphia_lookup"] == "unknown_to_worms"
    assert report[0]["aphia_lineage"] == ""
    assert "  AphiaIDs WoRMS does not know: 1 (1 rows): 1999999" in wl.summarize(report)
    assert "  rows compared: 0" in wl.summarize(report)


def test_an_id_that_was_never_asked_is_not_taken_for_one_worms_does_not_know(tmp_path: Path) -> None:
    """Guards against a snapshot taken for another table passing off its gaps as findings."""
    other = write_table(tmp_path / "other.csv", table_row("detritus", proposed="detritus"))
    snapshot = wl.build_snapshot(other, StubServices())
    table = write_table(
        tmp_path / "table.csv", table_row("Oithona", lineage=OITHONA, proposed="oithona", aphia="106485", ecotaxa="342")
    )

    (row,) = wl.rederive(wl.read_table(table), snapshot)

    assert (row["aphia_lookup"], row["name_lookup"], row["ecotaxa_lookup"]) == ("not_in_snapshot",) * 3


def test_a_record_that_redirects_is_compared_as_it_is_and_as_its_accepted_taxon(tmp_path: Path) -> None:
    """Guards against a superseded name being silently replaced, or its accepted taxon being ignored."""
    (row,) = compare(tmp_path, table_row("x", lineage=HETEROCAPSA, proposed="heterocapsa triquetra", aphia="110153"))

    assert row["aphia_taxon_status"] == "unaccepted"
    assert row["aphia_differs"] == ""
    assert row["aphia_accepted_id"] == "1346683"
    assert row["aphia_accepted_lineage"] == KRYPTOPERIDINIUM
    assert row["aphia_accepted_differs"] == "Family:different;Genus:different;Species:different"


def test_an_unaccepted_record_with_no_accepted_taxon_redirects_nowhere(tmp_path: Path) -> None:
    """Guards against inventing a redirect for a name WoRMS has abandoned without a successor."""
    table = "animalia>mollusca>gastropoda>thecosomata>>>"
    (row,) = compare(tmp_path, table_row("Thecosomata", lineage=table, proposed="thecosomata", aphia="13703"))

    assert row["aphia_taxon_status"] == "unaccepted"
    assert (row["aphia_accepted_id"], row["aphia_accepted_lineage"]) == ("", "")
    assert row["aphia_differs"] == ""


# ── Names ──────────────────────────────────────────────────────────────────────────────────
def test_a_name_with_no_match_derives_no_lineage(tmp_path: Path) -> None:
    """Guards against a label WoRMS does not know being given a lineage anyway."""
    assert wl.match_names(["detritus"], StubServices()) == {"detritus": []}

    (row,) = compare(tmp_path, table_row("detritus", proposed="detritus"))

    assert row["name_lookup"] == "no_match"
    assert (row["name_aphia_ids"], row["name_lineage"]) == ("", "")


def test_a_near_match_is_not_a_match(tmp_path: Path) -> None:
    """Guards against a misspelt label taking the lineage of whatever sounds like it."""
    assert wl.match_names(["Ciripedia"], StubServices()) == {"Ciripedia": []}

    (row,) = compare(tmp_path, table_row("Ciripedia", lineage="animalia>arthropoda>thecostraca>>>>", proposed="thecostraca"))

    assert row["name_lookup"] == "no_match"


def test_a_name_is_looked_up_as_it_is_written_but_single_spaced(tmp_path: Path) -> None:
    """Guards against the doubled space of one label of the paper's table hiding a name WoRMS knows."""
    services = StubServices()
    paramecium = "chromista>ciliophora>oligohymenophorea>peniculida>parameciidae>paramecium>bursaria"
    table = write_table(
        tmp_path / "table.csv", table_row("PARAMECIUM  BURSARIA", lineage=paramecium, proposed="paramecium bursaria")
    )

    snapshot = wl.build_snapshot(table, services)
    (row,) = wl.rederive(wl.read_table(table), snapshot)

    assert [name for key, name in services.asked("AphiaRecordsByMatchNames")[0] if key == "scientificnames[]"] == [
        "PARAMECIUM BURSARIA"
    ]
    assert (row["Raw_Labels"], row["name_lookup"], row["name_differs"]) == ("PARAMECIUM  BURSARIA", "matched", "")


def test_freshwater_and_terrestrial_taxa_are_not_left_out_of_the_name_lookup() -> None:
    """Guards against the matcher's default, marine taxa only, hiding the lake plankton of the table."""
    services = StubServices()

    wl.match_names(["Oithona"], services)

    assert ("marine_only", "false") in services.asked("AphiaRecordsByMatchNames")[0]


def test_an_unaccepted_name_redirects_to_its_valid_aphia_id(tmp_path: Path) -> None:
    """Guards against the lineage of the accepted taxon being lost when a label is a superseded name."""
    table = write_table(tmp_path / "table.csv", table_row("Heterocapsa_triquetra", lineage=KRYPTOPERIDINIUM, proposed="x"))
    snapshot = wl.build_snapshot(table, StubServices())
    (row,) = wl.rederive(wl.read_table(table), snapshot)

    assert snapshot["names"] == {"Heterocapsa_triquetra": [110153]}
    assert snapshot["worms"]["110153"]["accepted_id"] == 1346683
    assert snapshot["worms"]["1346683"]["name"] == "Kryptoperidinium triquetrum"
    assert (row["name_lookup"], row["name_aphia_ids"], row["name_taxon"]) == ("matched", "110153", "Heterocapsa triquetra")
    assert row["name_lineage"] == HETEROCAPSA
    assert row["name_accepted_id"] == "1346683"
    assert row["name_accepted_lineage"] == KRYPTOPERIDINIUM
    assert row["name_accepted_differs"] == ""


def test_a_name_shared_by_several_accepted_taxa_is_ambiguous_and_derives_no_lineage(tmp_path: Path) -> None:
    """Guards against a homonym being settled by chance: Ctenophora is a phylum of animals and three diatom genera."""
    (row,) = compare(tmp_path, table_row("Ctenophora", lineage=DIATOM_CTENOPHORA, proposed="ctenophora", aphia="163921"))

    assert row["name_lookup"] == "ambiguous"
    assert row["name_aphia_ids"] == "1248;163921;956054;956065"
    assert (row["name_taxon"], row["name_lineage"], row["name_label"]) == ("", "", "")
    assert row["name_is_table_taxon"] == "yes"


def test_among_several_matches_the_only_accepted_one_is_taken(tmp_path: Path) -> None:
    """Guards against an unaccepted homonym, here a sea slug, making a copepod genus ambiguous."""
    (row,) = compare(tmp_path, table_row("Oithona", lineage=OITHONA, proposed="oithona", aphia="106485"))

    assert (row["name_lookup"], row["name_aphia_ids"]) == ("matched", "106485")
    assert row["name_lineage"] == OITHONA
    assert row["name_differs"] == ""
    assert row["name_is_table_taxon"] == "yes"


def test_a_label_that_names_another_taxon_than_the_row_is_shown_as_such(tmp_path: Path) -> None:
    """Guards against a family label filed as one of its species passing for agreement."""
    (row,) = compare(
        tmp_path, table_row("Metridinidae", lineage=PLEUROMAMMA, proposed="pleuromamma abdominalis", aphia="104637")
    )

    assert (row["name_taxon"], row["name_taxon_rank"]) == ("Metridinidae", "Family")
    assert row["name_differs"] == "Genus:only_in_table;Species:only_in_table"
    assert row["name_label"] == "metridinidae"
    assert row["name_is_table_taxon"] == "no"


def test_a_record_listed_twice_for_one_name_does_not_make_the_name_ambiguous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guards against a duplicate in the matcher's answer, which WoRMS does produce, hiding a clean match."""
    monkeypatch.setitem(WORMS["matches"], "Thecosomata", [[13703, "exact"], [13703, "exact"]])

    (row,) = compare(tmp_path, table_row("Thecosomata", lineage="animalia>mollusca>gastropoda>thecosomata>>>", proposed="x"))

    assert (row["name_lookup"], row["name_aphia_ids"]) == ("matched", "13703")


# ── The services ───────────────────────────────────────────────────────────────────────────
def test_names_and_ids_are_asked_in_batches_the_service_accepts() -> None:
    """Guards against a request WoRMS refuses, and against a name of a later batch going unanswered."""
    services = StubServices()
    names = [f"Unknownus name{number}" for number in range(120)]

    matches = wl.match_names(names, services)
    records = wl.aphia_records(range(2000000, 2000120), services)

    assert sorted(matches) == sorted(names)
    assert len(records) == 120
    name_batches = [
        [name for key, name in params if key == "scientificnames[]"] for params in services.asked("AphiaRecordsByMatchNames")
    ]
    id_batches = services.asked("AphiaRecordsByAphiaIDs")
    assert [len(batch) for batch in name_batches] == [50, 50, 20]
    assert [len(batch) for batch in id_batches] == [50, 50, 20]


def test_an_answer_that_cannot_be_attributed_to_the_names_sent_stops_the_lookup() -> None:
    """Guards against candidates being handed to the wrong label when an answer is cut short."""

    class OneAnswerShort(StubServices):
        def get(self, url: str, params: object = None, timeout: object = None) -> Answer:
            return Answer(200, [[]])

    with pytest.raises(wl.ServiceError):
        wl.match_names(["Oithona", "Metridinidae"], OneAnswerShort())


def test_a_failure_that_passes_is_retried(clock: Clock) -> None:
    """Guards against one bad gateway or one reset connection ending a harvest of hundreds of requests."""
    services = Failing([503, requests.ConnectionError("connection reset"), 500])

    chain = wl.classification(135403, services)

    assert chain[-1] == ("Species", "Abylopsis tetragona")
    assert services.calls == 4
    assert clock.pauses[:3] == sorted(clock.pauses[:3])
    assert clock.pauses[0] > 0
    assert clock.pauses[2] > clock.pauses[0]


def test_a_service_that_keeps_failing_is_an_error_and_never_an_unknown_id() -> None:
    """Guards against an outage being recorded as 'WoRMS does not know these ids'."""
    services = Failing([500] * 50)

    with pytest.raises(wl.ServiceError):
        wl.aphia_records([135403], services)

    assert 1 < services.calls <= 10


def test_a_refused_request_is_not_repeated() -> None:
    """Guards against hammering a service that has said no."""
    services = Failing([403])

    with pytest.raises(wl.ServiceError):
        wl.classification(135403, services)

    assert services.calls == 1


def test_every_answer_is_followed_by_a_pause_that_grows_with_the_time_the_answer_took(clock: Clock) -> None:
    """Guards against a harvest that fires requests back to back, or keeps its pace when a service slows down."""

    class Slow(StubServices):
        def get(self, url: str, params: object = None, timeout: object = None) -> Answer:
            clock.now += 7.0
            return super().get(url, params=params, timeout=timeout)

    wl.classification(135403, StubServices())
    wl.classification(135403, Slow())

    quick, slow = clock.pauses
    assert quick >= 0.5
    assert slow >= 7.0


def test_every_request_carries_a_long_timeout(tmp_path: Path) -> None:
    """Guards against a harvest that hangs for ever, or gives up on a service that is merely slow."""
    services = StubServices()
    table = write_table(
        tmp_path / "table.csv", table_row("Oithona", lineage=OITHONA, proposed="oithona", aphia="106485", ecotaxa="342")
    )

    wl.build_snapshot(table, services)

    assert {url.split("/")[2] for url, _, _ in services.requests} == {"www.marinespecies.org", "ecotaxa.obs-vlfr.fr"}
    assert all(timeout is not None and timeout >= 60 for _, _, timeout in services.requests)


def test_the_client_name_identifies_nobody() -> None:
    """Guards against a header that tells the services who runs the tool or for which project."""
    headers = wl.new_session().headers

    assert re.fullmatch(r"[a-z]+(-[a-z]+)*/\d+(\.\d+)*", headers["User-Agent"])
    assert not re.search(r"plankton|inria|oceania|github|@|://", headers["User-Agent"], flags=re.IGNORECASE)
    assert "From" not in headers


# ── EcoTaxa ────────────────────────────────────────────────────────────────────────────────
def test_an_ecotaxa_lineage_runs_from_the_root_to_the_taxon_with_the_rank_of_every_ancestor() -> None:
    """Guards against a lineage read leaf first, or one whose ancestors have lost their ranks."""
    lineage = wl.ecotaxa_lineages([25828], StubServices())[25828]

    assert [(taxon["name"], taxon["rank"]) for taxon in lineage] == [
        ("Biota", "Superdomain"),
        ("Animalia", "Kingdom"),
        ("Arthropoda", "Phylum"),
        ("Crustacea", "Subphylum"),
        ("Multicrustacea", "Superclass"),
        ("Copepoda", "Class"),
    ]


def test_a_morphological_ecotaxa_entry_is_cut_back_to_its_last_valid_rank(tmp_path: Path) -> None:
    """Guards against 'nauplii<Crustacea' being filed as a taxon, or as the subphylum it hangs under."""
    table = write_table(
        tmp_path / "table.csv", table_row("nauplii<Crustacea", lineage="animalia>arthropoda>>>>>", ecotaxa="85116")
    )
    snapshot = wl.build_snapshot(table, StubServices())
    (row,) = wl.rederive(wl.read_table(table), snapshot)

    assert snapshot["ecotaxa"]["85116"]["type"] == "M"
    assert row["ecotaxa_lookup"] == "matched"
    assert row["ecotaxa_lineage"] == "animalia>arthropoda>>>>>"
    assert row["ecotaxa_label"] == "arthropoda"
    assert row["ecotaxa_differs"] == ""


def test_an_id_ecotaxa_does_not_know_has_no_lineage(tmp_path: Path) -> None:
    """Guards against an id of the legacy crosswalk being given a lineage, or stopping the harvest."""
    assert wl.ecotaxa_lineages([321], StubServices()) == {321: None}

    (row,) = compare(tmp_path, table_row("x", lineage=ABYLOPSIS, proposed="abylopsis tetragona", ecotaxa="321"))

    assert row["ecotaxa_lookup"] == "unknown_to_ecotaxa"
    assert row["ecotaxa_lineage"] == ""


def test_an_ecotaxa_lineage_whose_names_and_ids_do_not_line_up_stops_the_harvest() -> None:
    """Guards against ancestors being given each other's names when an answer is malformed."""

    class OneNameShort(StubServices):
        def get(self, url: str, params: object = None, timeout: object = None) -> Answer:
            taxa = super().get(url, params=params, timeout=timeout).json()
            return Answer(200, [{**taxon, "lineage": taxon["lineage"][1:]} for taxon in taxa])

    with pytest.raises(wl.ServiceError):
        wl.ecotaxa_lineages([25828], OneNameShort())


def test_an_ecotaxa_id_of_another_id_space_is_not_taken_for_the_taxon_of_the_row(tmp_path: Path) -> None:
    """Guards against a legacy id that happens to exist being compared as the row's taxon: 342 is Rhizaria in EcoTaxa."""
    diphyidae = "animalia>cnidaria>hydrozoa>siphonophorae>diphyidae>>"
    (row,) = compare(tmp_path, table_row("bract_Diphyidae", lineage=diphyidae, proposed="diphyidae", ecotaxa="321;342"))

    assert row["ecotaxa_lookup"] == "other_taxon"
    assert row["ecotaxa_taxa"] == "342=Rhizaria"
    assert (row["ecotaxa_lineage"], row["ecotaxa_differs"]) == ("", "")


def test_an_ecotaxa_id_that_names_the_row_gives_its_lineage(tmp_path: Path) -> None:
    """Guards against the id-space guard throwing away the ids that do belong to their rows."""
    (row,) = compare(
        tmp_path,
        table_row(
            "Copepoda<Multicrustacea",
            lineage="animalia>arthropoda>copepoda>calanoida>>>",
            proposed="calanoida",
            ecotaxa="25828",
        ),
    )

    assert row["ecotaxa_lookup"] == "matched"
    assert row["ecotaxa_lineage"] == "animalia>arthropoda>copepoda>>>>"
    assert row["ecotaxa_differs"] == "Order:only_in_table"
    assert row["ecotaxa_label"] == "copepoda"


# ── The snapshot ───────────────────────────────────────────────────────────────────────────
def test_a_snapshot_survives_the_round_trip_to_disk_and_is_written_the_same_twice(tmp_path: Path) -> None:
    """Guards against a snapshot that changes when it is saved, or whose bytes depend on the run."""
    snapshot = wl.build_snapshot(THREE_ROWS, StubServices())

    first = wl.write_snapshot(snapshot, tmp_path / "first.json")
    second = wl.write_snapshot(wl.load_snapshot(first), tmp_path / "second.json")

    assert wl.load_snapshot(first) == snapshot
    assert first.read_bytes() == second.read_bytes()


def test_a_snapshot_keeps_the_seven_ranks_and_the_redirects_and_not_the_answers() -> None:
    """Guards against the snapshot growing into a copy of the services' records."""
    snapshot = wl.build_snapshot(THREE_ROWS, StubServices())

    assert snapshot["worms"]["110153"] == {
        "name": "Heterocapsa triquetra",
        "rank": "Species",
        "status": "unaccepted",
        "accepted_id": 1346683,
        "ranks": HETEROCAPSA.split(">"),
    }
    assert snapshot["names"] == {"Heterocapsa_triquetra": [110153], "Metridinidae": [104092], "detritus": []}
    assert snapshot["ecotaxa"] == {"207": None, "240": None, "369": None, "666": None, "717": None}
    assert snapshot["provenance"]["taxonomy_csv_sha256"] == hashlib.sha256(THREE_ROWS.read_bytes()).hexdigest()


def test_a_snapshot_has_an_entry_for_every_record_a_report_can_meet(tmp_path: Path) -> None:
    """Guards against a report that finds a redirect or a candidate with no lineage behind it."""
    table = write_table(tmp_path / "table.csv", table_row("Oithona", lineage=OITHONA, proposed="oithona", aphia="104637"))

    worms = wl.build_snapshot(table, StubServices())["worms"]

    # The row's id and its accepted subspecies; both matches of the name and the accepted taxon of the homonym.
    assert sorted(worms, key=int) == ["104637", "106485", "138007", "534090", "596242"]
    assert all(len(entry["ranks"]) == 7 for entry in worms.values())


def test_a_file_that_is_not_a_snapshot_is_refused(tmp_path: Path) -> None:
    """Guards against a report computed from the wrong JSON file, the sibling authority snapshot for one."""
    other = tmp_path / "authority_snapshot.json"
    other.write_text(json.dumps({"provenance": {}, "worms": {}, "ncbi": {}, "wikidata": {}}), encoding="utf-8")

    with pytest.raises(wl.InputError, match="names, ecotaxa"):
        wl.load_snapshot(other)


# ── The command line ───────────────────────────────────────────────────────────────────────
def test_the_command_harvests_a_three_row_table_and_reports_on_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Guards the whole command: harvest, snapshot, figures and per-row file on three rows of the paper's table."""
    snapshot, rows_csv = tmp_path / "snapshot.json", tmp_path / "rows.csv"

    code = wl.main(
        ["--table", str(THREE_ROWS), "--snapshot", str(snapshot), "--refresh-snapshot", "--rows-csv", str(rows_csv), "--quiet"],
        session=StubServices(),
    )
    printed = capsys.readouterr().out

    assert code == 0
    assert printed.startswith("Taxonomy table: three_rows.csv (3 rows, sha256 ")
    assert section(printed, "The table's own rule") == [
        "  rows: 3",
        "  rows with a lineage: 2",
        "  proposed label is not the deepest rank of the row's lineage: 0",
    ]
    by_id = section(printed, "Lineage by AphiaID")
    assert "  rows with an AphiaID: 2 (2 distinct ids)" in by_id
    assert "  AphiaIDs WoRMS does not know: 0 (0 rows)" in by_id
    assert "  rows compared: 2" in by_id
    assert "  agreeing on every rank: 2" in by_id
    assert "  rows whose record is not the accepted one and redirects to it: 2" in by_id
    assert "    table agrees with the lineage of the accepted taxon: 1" in by_id
    by_name = section(printed, "Lineage by name")
    assert "  no exact match: 1" in by_name
    assert "  matched to one record: 2" in by_name
    assert "    the record is the row's AphiaID or its accepted taxon: 1" in by_name
    assert "  rows compared (matched, with a lineage): 2" in by_name
    assert "  agreeing on every rank: 1" in by_name
    assert "    Genus: 1 (0 different, 0 not in the table, 1 only in the table)" in by_name
    by_ecotaxa = section(printed, "Lineage by EcoTaxa id")
    assert "  rows with an ecotaxa_ID: 3 (5 distinct ids)" in by_ecotaxa
    assert "  rows none of whose ids EcoTaxa knows: 3" in by_ecotaxa
    with rows_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["Raw_Labels"] for row in rows] == ["Heterocapsa_triquetra", "Metridinidae", "detritus"]
    assert [row["aphia_differs"] for row in rows] == ["", "", ""]
    assert [row["name_differs"] for row in rows] == ["", "Genus:only_in_table;Species:only_in_table", ""]
    assert tuple(rows[0]) == wl.REPORT_COLUMNS


def test_the_report_runs_from_the_snapshot_alone_and_prints_the_same_text_every_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Guards against a report that needs the network, or that changes from one run to the next."""
    snapshot = tmp_path / "snapshot.json"
    arguments = ["--table", str(THREE_ROWS), "--snapshot", str(snapshot), "--rows-csv", str(tmp_path / "rows.csv"), "--quiet"]
    assert wl.main([*arguments, "--refresh-snapshot"], session=StubServices()) == 0
    harvested = capsys.readouterr().out
    rows = (tmp_path / "rows.csv").read_bytes()

    class NoServices:
        def get(self, url: str, params: object = None, timeout: object = None) -> Answer:
            raise AssertionError(f"the report asked a service: {url}")

    assert wl.main(arguments, session=NoServices()) == 0
    first = capsys.readouterr().out
    assert wl.main(arguments) == 0
    second = capsys.readouterr().out

    assert first == second == harvested
    assert (tmp_path / "rows.csv").read_bytes() == rows


def test_the_command_never_writes_the_taxonomy_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Guards the one thing the tool must not do: touch the hand-curated table, even when told to."""
    table = tmp_path / "table.csv"
    table.write_bytes(THREE_ROWS.read_bytes())
    snapshot = tmp_path / "snapshot.json"

    assert (
        wl.main(["--table", str(table), "--snapshot", str(snapshot), "--refresh-snapshot", "--quiet"], session=StubServices())
        == 0
    )
    assert wl.main(["--table", str(table), "--snapshot", str(snapshot), "--rows-csv", str(table), "--quiet"]) == 2
    assert (
        wl.main(["--table", str(table), "--snapshot", str(table), "--refresh-snapshot", "--quiet"], session=StubServices()) == 2
    )

    assert "never writes" in capsys.readouterr().err
    assert table.read_bytes() == THREE_ROWS.read_bytes()


def test_a_failed_harvest_leaves_the_snapshot_as_it_was(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Guards against a half-harvested snapshot replacing a good one when a service goes down."""
    snapshot = tmp_path / "snapshot.json"
    arguments = ["--table", str(THREE_ROWS), "--snapshot", str(snapshot), "--refresh-snapshot", "--quiet"]
    assert wl.main(arguments, session=StubServices()) == 0
    before = snapshot.read_bytes()

    assert wl.main(arguments, session=Failing([502] * 50)) == 2

    assert "error:" in capsys.readouterr().err
    assert snapshot.read_bytes() == before


def test_a_missing_snapshot_is_an_error_that_names_the_remedy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Guards against a traceback, or an empty report, when the snapshot has not been harvested."""
    assert wl.main(["--table", str(THREE_ROWS), "--snapshot", str(tmp_path / "absent.json")]) == 2

    assert "--refresh-snapshot" in capsys.readouterr().err


def test_a_file_that_is_not_a_taxonomy_table_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Guards against a report on a file whose columns the comparison would read as blanks."""
    table = tmp_path / "labels.csv"
    table.write_text("Dataset,Raw_Labels\nzooscan,Oithona\n", encoding="utf-8")

    assert wl.main(["--table", str(table), "--snapshot", str(tmp_path / "snapshot.json")]) == 2

    assert "proposed_label" in capsys.readouterr().err


def test_a_snapshot_taken_for_another_table_is_announced(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Guards against figures read as if the snapshot covered the table when it was harvested for another."""
    snapshot = tmp_path / "snapshot.json"
    assert (
        wl.main(
            ["--table", str(THREE_ROWS), "--snapshot", str(snapshot), "--refresh-snapshot", "--quiet"], session=StubServices()
        )
        == 0
    )
    capsys.readouterr()
    other = write_table(tmp_path / "other.csv", table_row("Oithona", lineage=OITHONA, proposed="oithona", aphia="106485"))

    assert wl.main(["--table", str(other), "--snapshot", str(snapshot), "--quiet"]) == 0
    out = capsys.readouterr().out

    assert "taken for another table (three_rows.csv" in out
    assert "  rows whose AphiaID is not in the snapshot: 1" in out


# ── The committed snapshot of the paper's table ────────────────────────────────────────────
def test_the_committed_snapshot_covers_the_table_of_the_paper() -> None:
    """Guards against the snapshot and the paper's table drifting apart, which would leave rows uncompared."""
    snapshot = wl.load_snapshot(wl.DEFAULT_SNAPSHOT_PATH)
    report = wl.rederive(wl.read_table(wl.DEFAULT_TABLE_PATH), snapshot)

    assert snapshot["provenance"]["taxonomy_csv_sha256"] == hashlib.sha256(wl.DEFAULT_TABLE_PATH.read_bytes()).hexdigest()
    assert not [row for row in report if "not_in_snapshot" in (row["aphia_lookup"], row["name_lookup"], row["ecotaxa_lookup"])]
    assert all(entry is None or len(entry["ranks"]) == 7 for entry in snapshot["worms"].values())
    assert wl.DEFAULT_SNAPSHOT_PATH.stat().st_size < 1_000_000


def test_the_bare_command_reports_on_the_table_of_the_paper_without_the_network(capsys: pytest.CaptureFixture[str]) -> None:
    """Guards the documented command: it must run from the committed files alone, the same way twice."""
    assert wl.main(["--quiet"]) == 0
    first = capsys.readouterr().out
    assert wl.main(["--quiet"]) == 0

    assert capsys.readouterr().out == first
    assert first.startswith("Taxonomy table: planktonzilla_taxonomy_paper.csv (1485 rows, sha256 e79b72ada025)")


def test_the_figures_of_the_reproduction_guide_are_the_ones_the_command_prints(capsys: pytest.CaptureFixture[str]) -> None:
    """Guards against a change of convention moving the agreement figures the guide quotes, unnoticed."""
    assert wl.main(["--quiet"]) == 0
    printed = capsys.readouterr().out

    assert section(printed, "The table's own rule") == [
        "  rows: 1485",
        "  rows with a lineage: 1293",
        "  proposed label is not the deepest rank of the row's lineage: 0",
    ]
    by_id = section(printed, "Lineage by AphiaID")
    assert by_id[:7] == [
        "  rows with an AphiaID: 1293 (596 distinct ids)",
        "  AphiaIDs WoRMS does not know: 0 (0 rows)",
        "  rows whose AphiaID is not in the snapshot: 0",
        "  rows whose aphia_ID is not a number: 0",
        "  rows compared: 1293",
        "  agreeing on every rank: 1274",
        "  differing on at least one rank: 19",
    ]
    assert "  proposed label is not the deepest rank of that lineage: 13" in by_id
    by_name = section(printed, "Lineage by name")
    assert "  no exact match: 662" in by_name
    assert "  ambiguous (several exact matches, the name alone does not decide): 26" in by_name
    assert "  rows compared (matched, with a lineage): 793" in by_name
    assert "  agreeing on every rank: 703" in by_name
    by_ecotaxa = section(printed, "Lineage by EcoTaxa id")
    assert "  rows with an ecotaxa_ID: 1118 (263 distinct ids)" in by_ecotaxa
    assert "  distinct ids EcoTaxa knows: 16" in by_ecotaxa
    assert "  rows compared (the id names the row's taxon): 0" in by_ecotaxa


def test_the_two_sources_the_guide_names_among_the_unmatched_annotations_count_as_it_says() -> None:
    """Guards the guide's sentence on the 474 annotations WoRMS does not match: per source it can only be checked row by row.

    It read "every lineage row" of JEDI-Oceans (65) and of PlanktonSet 1.0 (110) until the rows
    were counted: one of the 110, `ephyra`, has two exact matches and is one of the 26 homonyms.
    """
    report = wl.rederive(wl.read_table(wl.DEFAULT_TABLE_PATH), wl.load_snapshot(wl.DEFAULT_SNAPSHOT_PATH))
    with_lineage = [row for row in report if row["table_lineage"]]

    def lookups(source: str) -> Counter:
        return Counter(row["name_lookup"] for row in with_lineage if row["Dataset"] == source)

    assert Counter(row["name_lookup"] for row in with_lineage) == {"matched": 793, "no_match": 474, "ambiguous": 26}
    assert lookups("jedioceans") == {"no_match": 65}
    assert lookups("planktonset1.0") == {"no_match": 109, "ambiguous": 1}
    (homonym,) = [row for row in with_lineage if row["Dataset"] == "planktonset1.0" and row["name_lookup"] == "ambiguous"]
    assert (homonym["Raw_Labels"], homonym["name_aphia_ids"]) == ("ephyra", "585944;1561428")
    unmatched = {(row["Dataset"], row["Raw_Labels"]) for row in with_lineage if row["name_lookup"] == "no_match"}
    assert {("jedioceans", "LClass_26.Chaetognatha"), ("planktonset1.0", "acantharia_protist")} <= unmatched
