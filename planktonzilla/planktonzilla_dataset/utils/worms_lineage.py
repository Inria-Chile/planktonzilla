"""
(c) Inria

worms_lineage.py
================
Re-derive the taxonomic lineage of every class label from WoRMS and EcoTaxa, and report how far
a taxonomy table agrees with it.

Why this exists
---------------
Section 2.1 of the paper (arXiv:2606.00080) says that the lineage of every class label was
retrieved from WoRMS, that "for EcoTaxa datasets, the last valid taxonomic rank was extracted
from the provided lineage", and that "when a valid lineage was found, the proposed label
corresponded to the deepest valid taxonomic rank". Apart from this module, the repository holds
the result of that step, the hand-curated taxonomy table, and one WoRMS client,
``verify_taxonomy_ids.py``, which fetches the record and the classification of each AphiaID the
table already carries and tests the rank cells of the rows that carry it against that chain.
Nothing else derives a lineage from WoRMS for a label: no other code reduces a WoRMS
classification to the seven ranks of the table and its deepest-rank label, or asks WoRMS for a
name.

This module is that step, written so that its outcome can be laid next to the table. It
re-derives and reports; it NEVER writes the taxonomy table, which stays the versioned record of
the harmonisation.

What is derived
---------------
* :func:`classification` fetches the classification of an AphiaID, a chain of every rank WoRMS
  knows between the root and the taxon.
* :func:`seven_ranks` reduces a chain to the seven ranks of the table with the conventions of
  the paper's table: lower case, no subgenus, ``Species`` holding the epithet only, and a
  placeholder rank (``Chaetocerotanae incertae sedis``) written as the taxon it stands under.
  Ranks between the seven (subphylum, superfamily, subgenus, ...) and below the species are
  dropped.
* :func:`deepest_valid_rank` gives the deepest of the seven ranks a lineage reaches and the label
  the table spells for it (the binomial at species level).
* :func:`match_names` asks the WoRMS name matcher (TAXAMATCH) for the records a label names.
  Only exact matches count; a phonetic or near match is a suggestion, not a retrieval.
* :func:`ecotaxa_lineages` does the same from an EcoTaxa taxon id. A morphological entry
  (``nauplii<Crustacea``) carries no rank, so the reduction keeps what its ancestors hold of the
  seven ranks, here Animalia and Arthropoda: the footnote's "last valid taxonomic rank". The
  paper's table files such annotations (``part<Crustacea``, ``nauplii_Crustacea``) under
  ``arthropoda`` too.

What is reported
----------------
:func:`rederive` compares every row of a table with three re-derivations:

* by AphiaID: the classification of the row's ``aphia_ID``;
* by name: the classification of the record the WoRMS matcher returns for ``Raw_Labels``, sent
  as it is written. One exact match is taken; among several, the only accepted one; otherwise the
  name is ambiguous and no lineage is derived from it;
* by EcoTaxa id: the lineage of the ``ecotaxa_ID``, but only when EcoTaxa knows the id as the
  row's own taxon. In the paper's table that column is a legacy crosswalk from another id space
  (KI-35 in KNOWN_ISSUES.md), and an id from another space that happens to exist names an
  unrelated taxon.

For each it gives the lineage, the ranks on which it differs from the table (``different``,
``not_in_table``, ``only_in_table``) and the label of its deepest rank. When WoRMS says the
record is not the accepted one, the lineage of the accepted taxon is compared as well, because
the paper does not say which of the two a "valid lineage" is; the report shows which one the
table follows. The table's own deepest-rank rule (``proposed_label`` against the row's lineage)
is checked without any service.

Two stages, one of which is offline
-----------------------------------
``--refresh-snapshot`` queries WoRMS and EcoTaxa and writes a compact snapshot: per AphiaID its
name, rank, status, accepted id and seven ranks; per label the AphiaIDs of its exact matches;
per EcoTaxa id its name and seven ranks. The raw answers are not kept. Without that flag the
report is computed from the snapshot alone, opens no connection and prints the same text on
every run. A snapshot records three different things and the report keeps them apart: an id the
service knows, an id the service does not know (``null``), and an id that was never asked
(absent: the snapshot was taken for another table).

The harvest is deliberately slow: one request at a time, a pause after each answer at least as
long as the answer took, a long timeout, a few retries with a growing delay, and a failure
instead of a guess when a service keeps refusing. The requests carry public taxon names and
identifiers of the table and nothing else.

Usage
-----
    pz_worms_lineage                                # report for the paper's table, offline
    pz_worms_lineage --rows-csv lineage_rows.csv    # ... and the per-row comparison
    pz_worms_lineage --table planktonzilla/planktonzilla_dataset/planktonzilla_taxonomy.csv \\
        --snapshot worms_lineage_head.json --refresh-snapshot         # another table (network)
"""

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from planktonzilla.planktonzilla_dataset.constants import TAXONOMY_RANKS
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────────────────
HERE = Path(__file__).parent
# The table the paper's dataset was built from; the table at HEAD has been curated since.
DEFAULT_TABLE_PATH = HERE.parents[1] / "paper" / "data" / "planktonzilla_taxonomy_paper.csv"
DEFAULT_SNAPSHOT_PATH = HERE / "worms_lineage_paper_snapshot.json"

# ── Services ───────────────────────────────────────────────────────────────────────────────
WORMS_REST = "https://www.marinespecies.org/rest"
ECOTAXA_API = "https://ecotaxa.obs-vlfr.fr/api"

# A client name and nothing more: the header must not say who runs the tool or for which project.
USER_AGENT = "taxon-lineage-client/1.0"

# Politeness. Requests go out one at a time, and the pause after an answer is at least as long as
# the answer took, so the client never uses more than half of a service's time and slows down
# with it.
MIN_PAUSE_S = 0.5
REQUEST_TIMEOUT_S = 120
MAX_ATTEMPTS = 5
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
WORMS_BATCH = 50  # the most AphiaRecordsByAphiaIDs and AphiaRecordsByMatchNames accept per request
ECOTAXA_BATCH = 100

# The matcher also proposes phonetic and near matches, and "exact_replaced" ones that have turned
# a label into an unrelated genus; a lineage is only derived from a name WoRMS knows as written.
EXACT_MATCH_TYPES = frozenset({"exact", "exact_subgenus"})

# WoRMS fills a rank it cannot decide with a placeholder, "<parent> incertae sedis". The paper's
# table never spells one out: where WoRMS has "Chaetocerotanae incertae sedis" it has
# "chaetocerotanae", on 34 of the 35 rows concerned. The table curated since leaves such a rank
# empty, so compared with that one a placeholder shows as a rank that is "not in the table".
INCERTAE_SEDIS = " incertae sedis"

# ── Table and report columns ───────────────────────────────────────────────────────────────
TABLE_COLUMNS = ("Dataset", "Raw_Labels", *TAXONOMY_RANKS, "proposed_label", "aphia_ID", "ecotaxa_ID")

_WORMS_SUFFIXES = (
    "taxon",
    "taxon_rank",
    "taxon_status",
    "lineage",
    "differs",
    "label",
    "accepted_id",
    "accepted_lineage",
    "accepted_differs",
)
REPORT_COLUMNS = (
    "Dataset",
    "Raw_Labels",
    "proposed_label",
    "table_lineage",
    "table_label",
    "label_is_deepest",
    "aphia_ID",
    "aphia_lookup",
    *(f"aphia_{suffix}" for suffix in _WORMS_SUFFIXES),
    "name_lookup",
    "name_aphia_ids",
    *(f"name_{suffix}" for suffix in _WORMS_SUFFIXES),
    "name_is_table_taxon",
    "ecotaxa_ID",
    "ecotaxa_lookup",
    "ecotaxa_taxa",
    "ecotaxa_lineage",
    "ecotaxa_differs",
    "ecotaxa_label",
)

_WHITESPACE = re.compile(r"\s+")
_PARENTHETICAL = re.compile(r"\s*\([^)]*\)")
_FLOAT_INT = re.compile(r"^(\d+)\.0+$")


class ServiceError(RuntimeError):
    """A service refused a request or kept failing; nothing is concluded from such an answer."""


class InputError(ValueError):
    """The table or the snapshot cannot be used as given."""


# ── Table conventions ──────────────────────────────────────────────────────────────────────
def norm_name(value: str | None) -> str:
    """Spell a taxon or rank name the way the table does.

    The table is lower case; WoRMS capitalises, writes subgenera in parentheses
    (``Calanus (Calanus) finmarchicus``) and names some ranks twice (``Phylum (Division)``).

    Args:
        value: A name from the table or from a service.

    Returns:
        The name in lower case, without parentheticals, single-spaced; ``""`` for a blank.
    """
    if not value:
        return ""
    return _WHITESPACE.sub(" ", _PARENTHETICAL.sub("", str(value))).strip().lower()


def read_table(table_path: Path) -> list[dict[str, str]]:
    """Read a taxonomy table as string-valued rows.

    Args:
        table_path: The taxonomy CSV.

    Returns:
        One dict per row, a blank cell being ``""``.

    Raises:
        InputError: The file lacks one of the columns the comparison reads.
    """
    with Path(table_path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in TABLE_COLUMNS if column not in (reader.fieldnames or ())]
        if missing:
            raise InputError(f"{table_path} is not a taxonomy table: no column {', '.join(missing)}")
        return [{column: value or "" for column, value in row.items()} for row in reader]


def table_ranks(row: Mapping[str, str]) -> dict[str, str | None]:
    """The seven rank cells of a table row, normalised, a blank cell being ``None``."""
    return {rank: norm_name(row.get(rank)) or None for rank in TAXONOMY_RANKS}


def aphia_id_of(row: Mapping[str, str]) -> str:
    """The row's AphiaID as WoRMS writes it; the table stores ``"135336.0"`` (KI-12)."""
    cell = (row.get("aphia_ID") or "").strip()
    match = _FLOAT_INT.match(cell)
    return match.group(1) if match else cell


def ecotaxa_ids_of(row: Mapping[str, str]) -> list[str]:
    """The ids of the row's ``ecotaxa_ID`` cell, which holds one id or several joined by ``;``."""
    return [part.strip() for part in (row.get("ecotaxa_ID") or "").split(";") if part.strip()]


def lookup_name(row: Mapping[str, str]) -> str:
    """The name looked up for a row: its annotation as written, single-spaced.

    The matcher fails on a doubled space, and nothing else is touched: what WoRMS makes of a
    decorated label (``Copepoda<Multicrustacea``, ``Chaetoceros_spp``) is part of the result.
    """
    return " ".join((row.get("Raw_Labels") or "").split())


# ── Lineages ───────────────────────────────────────────────────────────────────────────────
def seven_ranks(chain: Iterable[tuple[str, str]]) -> dict[str, str | None]:
    """Reduce a root-to-leaf chain of ``(rank, name)`` to the seven ranks of the table.

    Args:
        chain: The classification, root first. Ranks are named as the service names them.

    Returns:
        ``{rank: name}`` for the seven ranks, with the conventions of the paper's table: lower
        case, no subgenus, ``Species`` holding the epithet only, and a placeholder such as
        ``Chaetocerotanae incertae sedis`` written as the taxon it stands under. A rank the chain
        does not have is ``None``; ranks between the seven and below the species are dropped.
    """
    columns = {rank.lower(): rank for rank in TAXONOMY_RANKS}
    ranks: dict[str, str | None] = dict.fromkeys(TAXONOMY_RANKS)
    for rank, name in chain:
        column = columns.get(norm_name(rank))
        if column and norm_name(name):
            ranks[column] = norm_name(name).removesuffix(INCERTAE_SEDIS)
    if ranks["Species"]:
        genus, _, epithet = ranks["Species"].partition(" ")
        ranks["Species"] = epithet or genus
        # A species placed straight under a family or an order still names its genus.
        if epithet and not ranks["Genus"]:
            ranks["Genus"] = genus
    return ranks


def deepest_valid_rank(ranks: Mapping[str, str | None]) -> tuple[str, str]:
    """The deepest of the seven ranks a lineage reaches, and the label the table gives it.

    A gap higher up does not stop the search: WoRMS has taxa without an order or a family.

    Args:
        ranks: A lineage as :func:`seven_ranks` or :func:`table_ranks` returns it.

    Returns:
        ``(rank, label)``, the label being the name at that rank or, at species level, the
        binomial; ``("", "")`` for a lineage without any rank.
    """
    for rank in reversed(TAXONOMY_RANKS):
        if ranks.get(rank):
            if rank == "Species":
                return rank, " ".join(part for part in (ranks.get("Genus"), ranks[rank]) if part)
            return rank, ranks[rank]
    return "", ""


def compare_ranks(table: Mapping[str, str | None], derived: Mapping[str, str | None]) -> list[tuple[str, str]]:
    """Rank-by-rank differences between a table lineage and a re-derived one.

    Args:
        table: The lineage of the table row.
        derived: The lineage it is compared with.

    Returns:
        ``(rank, kind)`` for every differing rank, in rank order: ``different`` when both name
        the rank and disagree, ``not_in_table`` when only the re-derived lineage has it,
        ``only_in_table`` when only the table has it. Empty when they agree on every rank.
    """
    differences = []
    for rank in TAXONOMY_RANKS:
        ours, theirs = table.get(rank), derived.get(rank)
        if ours == theirs:
            continue
        differences.append((rank, "different" if ours and theirs else "not_in_table" if theirs else "only_in_table"))
    return differences


def format_lineage(ranks: Mapping[str, str | None]) -> str:
    """A lineage as one cell: seven slots joined by ``>``, an empty slot for a missing rank."""
    return ">".join(ranks.get(rank) or "" for rank in TAXONOMY_RANKS) if any(ranks.values()) else ""


def _format_differences(differences: Sequence[tuple[str, str]]) -> str:
    return ";".join(f"{rank}:{kind}" for rank, kind in differences)


# ── Services ───────────────────────────────────────────────────────────────────────────────
def new_session() -> requests.Session:
    """A session that asks for JSON under a client name that identifies no one."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return session


def fetch_json(session: requests.Session, url: str, params: Any = None) -> Any:
    """GET a JSON document, politely.

    Args:
        session: Session to issue the request on.
        url: Absolute URL.
        params: Query parameters, as ``requests`` takes them.

    Returns:
        The decoded document, or ``None`` when the service has nothing by that id or name:
        WoRMS then answers ``204 No Content`` and EcoTaxa a JSON ``null``.

    Raises:
        ServiceError: The service refused the request, or still failed at the last of
            ``MAX_ATTEMPTS`` tries. A failure is never read as "unknown".
    """
    delay = 2.0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = time.monotonic()
        try:
            response = session.get(url, params=params, timeout=REQUEST_TIMEOUT_S)
            status = response.status_code
            document = response.json() if status == 200 else None
        except requests.RequestException as error:
            problem = f"{type(error).__name__}: {error}"
        else:
            if status in (200, 204):
                time.sleep(max(MIN_PAUSE_S, time.monotonic() - started))
                return document
            if status not in RETRY_STATUSES:
                raise ServiceError(f"{url} answered HTTP {status}")
            problem = f"HTTP {status}"
        if attempt < MAX_ATTEMPTS:
            logger.warning("%s: %s (attempt %d of %d), next try in %.0f s", url, problem, attempt, MAX_ATTEMPTS, delay)
            time.sleep(delay)
            delay *= 2
    raise ServiceError(f"{url} failed {MAX_ATTEMPTS} times, last with {problem}")


def _batches(items: Sequence, size: int) -> Iterator[Sequence]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def aphia_records(aphia_ids: Iterable[int], session: requests.Session) -> dict[int, dict | None]:
    """Fetch the WoRMS records of AphiaIDs: name, rank, status and the accepted id.

    Args:
        aphia_ids: The ids to look up.
        session: Session to query WoRMS on.

    Returns:
        ``{aphia_id: record}``, the record being ``None`` for an id WoRMS does not know.
    """
    wanted = sorted(set(aphia_ids))
    records: dict[int, dict | None] = dict.fromkeys(wanted)
    for batch in _batches(wanted, WORMS_BATCH):
        answer = fetch_json(session, f"{WORMS_REST}/AphiaRecordsByAphiaIDs", [("aphiaids[]", aphia_id) for aphia_id in batch])
        # WoRMS answers null in the place of an id it has no record of.
        for record in answer or []:
            if record and record["AphiaID"] in records:
                records[record["AphiaID"]] = record
    return records


def classification(aphia_id: int, session: requests.Session) -> list[tuple[str, str]] | None:
    """Fetch the classification of an AphiaID.

    Args:
        aphia_id: The taxon.
        session: Session to query WoRMS on.

    Returns:
        The chain of ``(rank, name)`` from the root to the taxon, with every rank WoRMS has in
        between; ``None`` when WoRMS does not know the id.
    """
    node = fetch_json(session, f"{WORMS_REST}/AphiaClassificationByAphiaID/{aphia_id}")
    if not node:
        return None
    chain = []
    # WoRMS nests the classification: each rank holds the next one as its ``child``.
    while node:
        chain.append((node.get("rank") or "", node.get("scientificname") or ""))
        node = node.get("child")
    return chain


def match_names(names: Iterable[str], session: requests.Session) -> dict[str, list[dict]]:
    """Look names up with the WoRMS name matcher (TAXAMATCH), freshwater and terrestrial taxa included.

    Args:
        names: The names to look up, sent as they are.
        session: Session to query WoRMS on.

    Returns:
        ``{name: records}`` with the records WoRMS matches exactly, none for a name it does not
        know as written. A record carries its ``status`` and, when it is not the accepted one,
        the ``valid_AphiaID`` it redirects to.

    Raises:
        ServiceError: Also when an answer cannot be attributed to the names that were sent.
    """
    wanted = sorted(set(names))
    matches: dict[str, list[dict]] = {}
    for batch in _batches(wanted, WORMS_BATCH):
        params = [*(("scientificnames[]", name) for name in batch), ("marine_only", "false")]
        # One list of candidates per name, in the order sent; no content when no name matches.
        answer = fetch_json(session, f"{WORMS_REST}/AphiaRecordsByMatchNames", params) or [[] for _ in batch]
        if len(answer) != len(batch):
            raise ServiceError(f"WoRMS matched {len(answer)} names for a request of {len(batch)}")
        for name, candidates in zip(batch, answer, strict=True):
            matches[name] = [record for record in candidates or [] if record.get("match_type") in EXACT_MATCH_TYPES]
    return matches


def ecotaxa_taxa(taxon_ids: Iterable[int], session: requests.Session) -> dict[int, dict | None]:
    """Fetch EcoTaxa taxa by id.

    Args:
        taxon_ids: EcoTaxa taxon ids.
        session: Session to query EcoTaxa on.

    Returns:
        ``{taxon_id: taxon}``, the taxon being ``None`` for an id EcoTaxa does not know.
    """
    wanted = sorted(set(taxon_ids))
    taxa: dict[int, dict | None] = dict.fromkeys(wanted)
    for batch in _batches(wanted, ECOTAXA_BATCH):
        answer = fetch_json(session, f"{ECOTAXA_API}/taxon_set/query", {"ids": ",".join(map(str, batch))})
        for taxon in answer or []:
            if taxon["id"] in taxa:
                taxa[taxon["id"]] = taxon
    return taxa


def ecotaxa_lineages(taxon_ids: Iterable[int], session: requests.Session) -> dict[int, list[dict] | None]:
    """Fetch the lineage of EcoTaxa taxa, from the root down to each taxon.

    A taxon names its ancestors but not their ranks, so the ancestors are fetched as well.

    Args:
        taxon_ids: EcoTaxa taxon ids.
        session: Session to query EcoTaxa on.

    Returns:
        ``{taxon_id: lineage}``, the lineage being the taxa from the root to the taxon itself,
        each with its ``name`` and ``rank`` (``None`` on morphological entries and deprecated
        taxa); ``None`` for an id EcoTaxa does not know.
    """
    taxa = ecotaxa_taxa(taxon_ids, session)
    ancestor_ids = {ancestor_id for taxon in taxa.values() if taxon for ancestor_id in taxon["id_lineage"]}
    known = {**taxa, **ecotaxa_taxa(ancestor_ids - taxa.keys(), session)}
    lineages: dict[int, list[dict] | None] = {}
    for taxon_id, taxon in taxa.items():
        if taxon is None:
            lineages[taxon_id] = None
            continue
        if len(taxon["id_lineage"]) != len(taxon["lineage"]):
            raise ServiceError(f"EcoTaxa taxon {taxon_id}: the lineage has not one name per id")
        # EcoTaxa lists a lineage from the taxon up to the root.
        path = zip(reversed(taxon["id_lineage"]), reversed(taxon["lineage"]), strict=True)
        lineages[taxon_id] = [known.get(node_id) or {"id": node_id, "name": name, "rank": None} for node_id, name in path]
    return lineages


# ── Snapshot ───────────────────────────────────────────────────────────────────────────────
def build_snapshot(table_path: Path, session: requests.Session) -> dict:
    """Query WoRMS and EcoTaxa for everything a table refers to.

    Args:
        table_path: The taxonomy table. It is read, never written.
        session: Session to query the services on.

    Returns:
        The snapshot, ready for :func:`write_snapshot`.

    Raises:
        ServiceError: A service refused or kept failing. No partial snapshot is returned.
    """
    rows = read_table(table_path)
    table_ids = {int(aphia_id) for row in rows if (aphia_id := aphia_id_of(row)).isdigit()}
    names = {name for row in rows if (name := lookup_name(row))}
    taxon_ids = {int(taxon_id) for row in rows for taxon_id in ecotaxa_ids_of(row) if taxon_id.isdigit()}
    logger.info("to look up: %d AphiaIDs, %d names, %d EcoTaxa ids", len(table_ids), len(names), len(taxon_ids))

    records = aphia_records(table_ids, session)
    matches = match_names(names, session)
    for candidates in matches.values():
        for record in candidates:
            records.setdefault(record["AphiaID"], record)
    # The accepted taxa that records redirect to are compared too, so they need a lineage.
    accepted_ids = {record["valid_AphiaID"] for record in records.values() if record and record.get("valid_AphiaID")}
    records.update(aphia_records(accepted_ids - records.keys(), session))

    worms: dict[str, dict | None] = {}
    for count, (aphia_id, record) in enumerate(sorted(records.items()), start=1):
        if record is None:
            worms[str(aphia_id)] = None
        else:
            ranks = seven_ranks(classification(aphia_id, session) or [])
            worms[str(aphia_id)] = {
                "name": record.get("scientificname") or "",
                "rank": record.get("rank") or "",
                "status": record.get("status") or "",
                "accepted_id": record.get("valid_AphiaID"),
                "ranks": [ranks[rank] for rank in TAXONOMY_RANKS],
            }
        if count % 50 == 0:
            logger.info("classifications: %d of %d", count, len(records))

    ecotaxa: dict[str, dict | None] = {}
    for taxon_id, lineage in sorted(ecotaxa_lineages(taxon_ids, session).items()):
        if lineage is None:
            ecotaxa[str(taxon_id)] = None
            continue
        taxon = lineage[-1]
        ranks = seven_ranks((node.get("rank") or "", node.get("name") or "") for node in lineage)
        ecotaxa[str(taxon_id)] = {
            "name": taxon.get("name") or "",
            "display_name": taxon.get("display_name") or "",
            "type": taxon.get("type") or "",
            "aphia_id": taxon.get("aphia_id"),
            "ranks": [ranks[rank] for rank in TAXONOMY_RANKS],
        }

    return {
        "provenance": {
            "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "tool": "planktonzilla.planktonzilla_dataset.utils.worms_lineage",
            "taxonomy_csv": Path(table_path).name,
            "taxonomy_csv_sha256": hashlib.sha256(Path(table_path).read_bytes()).hexdigest(),
            "taxonomy_csv_rows": len(rows),
            "sources": {"worms": WORMS_REST, "ecotaxa": ECOTAXA_API},
        },
        "worms": worms,
        # WoRMS can list the same record twice for one name.
        "names": {name: sorted({record["AphiaID"] for record in candidates}) for name, candidates in matches.items()},
        "ecotaxa": ecotaxa,
    }


def write_snapshot(snapshot: Mapping[str, Mapping], path: Path) -> Path:
    """Write a snapshot with sorted keys and one entry per line: small, and readable in a diff.

    Args:
        snapshot: Snapshot from :func:`build_snapshot`.
        path: Destination file.

    Returns:
        The path written.
    """
    sections = []
    for section in sorted(snapshot):
        entries = snapshot[section]
        body = ",\n".join(
            f"  {json.dumps(key, ensure_ascii=False)}: "
            f"{json.dumps(entries[key], sort_keys=True, ensure_ascii=False, separators=(',', ':'))}"
            for key in sorted(entries)
        )
        sections.append(f' "{section}": {{\n{body}\n }}')
    Path(path).write_text("{\n" + ",\n".join(sections) + "\n}\n", encoding="utf-8")
    logger.info("snapshot written: %s (%.1f KB)", path, Path(path).stat().st_size / 1024)
    return Path(path)


def load_snapshot(path: Path) -> dict:
    """Load a snapshot.

    Args:
        path: Snapshot file.

    Returns:
        The snapshot dict.

    Raises:
        InputError: There is no snapshot at ``path``, or the file is not one.
    """
    if not Path(path).exists():
        raise InputError(f"no snapshot at {path}: run with --refresh-snapshot first")
    snapshot = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [section for section in ("provenance", "worms", "names", "ecotaxa") if section not in snapshot]
    if missing:
        raise InputError(f"{path} is not a lineage snapshot: no section {', '.join(missing)}")
    return snapshot


# ── Report ─────────────────────────────────────────────────────────────────────────────────
def resolve_name(candidates: Sequence[int], worms: Mapping[str, dict | None]) -> int | None:
    """The record a name stands for among its exact matches.

    Args:
        candidates: AphiaIDs of the exact matches of the name.
        worms: The ``worms`` section of a snapshot.

    Returns:
        The only match, or the only accepted one among several; ``None`` when the name alone does
        not decide (homonyms in two kingdoms, a life stage that is also a genus).
    """
    accepted = [aphia_id for aphia_id in candidates if (worms.get(str(aphia_id)) or {}).get("status") == "accepted"]
    chosen = candidates if len(candidates) == 1 else accepted
    return chosen[0] if len(chosen) == 1 else None


def _snapshot_ranks(entry: Mapping) -> dict[str, str | None]:
    return dict(zip(TAXONOMY_RANKS, entry["ranks"], strict=True))


def _accepted_id(aphia_id: str, worms: Mapping[str, dict | None]) -> str:
    """The id of the accepted taxon of a record, which is the record itself when it does not redirect."""
    return str((worms.get(aphia_id) or {}).get("accepted_id") or aphia_id)


def _worms_columns(
    prefix: str, aphia_id: str, table: Mapping[str, str | None], worms: Mapping[str, dict | None]
) -> dict[str, str]:
    """The report columns of one WoRMS record: its lineage and, when it redirects, the accepted one."""
    entry = worms[aphia_id]
    ranks = _snapshot_ranks(entry)
    columns = {
        f"{prefix}_taxon": entry["name"],
        f"{prefix}_taxon_rank": entry["rank"],
        f"{prefix}_taxon_status": entry["status"],
        f"{prefix}_lineage": format_lineage(ranks),
        f"{prefix}_differs": _format_differences(compare_ranks(table, ranks)),
        f"{prefix}_label": deepest_valid_rank(ranks)[1],
    }
    accepted_id = _accepted_id(aphia_id, worms)
    if accepted_id != aphia_id and worms.get(accepted_id):
        accepted_ranks = _snapshot_ranks(worms[accepted_id])
        columns[f"{prefix}_accepted_id"] = accepted_id
        columns[f"{prefix}_accepted_lineage"] = format_lineage(accepted_ranks)
        columns[f"{prefix}_accepted_differs"] = _format_differences(compare_ranks(table, accepted_ranks))
    return columns


def _names_row(taxon: Mapping, row: Mapping[str, str]) -> bool:
    """Whether an EcoTaxa taxon is the one a row is about, going by its name or display name."""
    row_names = {norm_name(row["Raw_Labels"]), norm_name(row["proposed_label"])} - {""}
    return bool(row_names & {norm_name(taxon["name"]), norm_name(taxon["display_name"])})


def _ecotaxa_columns(row: Mapping[str, str], table: Mapping[str, str | None], ecotaxa: Mapping) -> dict[str, str]:
    taxon_ids = ecotaxa_ids_of(row)
    columns = {"ecotaxa_ID": ";".join(taxon_ids)}
    if not taxon_ids:
        return columns
    if any(taxon_id not in ecotaxa for taxon_id in taxon_ids):
        return columns | {"ecotaxa_lookup": "not_in_snapshot"}
    known = [(taxon_id, ecotaxa[taxon_id]) for taxon_id in taxon_ids if ecotaxa[taxon_id]]
    columns["ecotaxa_taxa"] = ";".join(f"{taxon_id}={taxon['name']}" for taxon_id, taxon in known)
    if not known:
        return columns | {"ecotaxa_lookup": "unknown_to_ecotaxa"}
    # An id of another id space that happens to exist names an unrelated taxon (KI-35): its
    # lineage says nothing about the row.
    own = next((taxon for _, taxon in known if _names_row(taxon, row)), None)
    if own is None:
        return columns | {"ecotaxa_lookup": "other_taxon"}
    ranks = _snapshot_ranks(own)
    return columns | {
        "ecotaxa_lookup": "matched",
        "ecotaxa_lineage": format_lineage(ranks),
        "ecotaxa_differs": _format_differences(compare_ranks(table, ranks)),
        "ecotaxa_label": deepest_valid_rank(ranks)[1],
    }


def _row_report(row: Mapping[str, str], snapshot: Mapping[str, Mapping]) -> dict[str, str]:
    worms, names = snapshot["worms"], snapshot["names"]
    table = table_ranks(row)
    table_label = deepest_valid_rank(table)[1]
    report = dict.fromkeys(REPORT_COLUMNS, "")
    report.update(
        {
            "Dataset": row["Dataset"],
            "Raw_Labels": row["Raw_Labels"],
            "proposed_label": row["proposed_label"],
            "table_lineage": format_lineage(table),
            "table_label": table_label,
            "label_is_deepest": ("yes" if norm_name(row["proposed_label"]) == table_label else "no") if table_label else "",
        }
    )

    aphia_id = aphia_id_of(row)
    report["aphia_ID"] = aphia_id
    if aphia_id and not aphia_id.isdigit():
        report["aphia_lookup"] = "not_a_number"
    elif aphia_id and aphia_id not in worms:
        report["aphia_lookup"] = "not_in_snapshot"
    elif aphia_id and worms[aphia_id] is None:
        report["aphia_lookup"] = "unknown_to_worms"
    elif aphia_id:
        report["aphia_lookup"] = "found"
        report.update(_worms_columns("aphia", aphia_id, table, worms))

    name = lookup_name(row)
    if name and name not in names:
        report["name_lookup"] = "not_in_snapshot"
    elif name:
        candidates = names[name]
        match = resolve_name(candidates, worms)
        retained = [str(aphia_id) for aphia_id in (candidates if match is None else [match])]
        report["name_aphia_ids"] = ";".join(retained)
        if not candidates:
            report["name_lookup"] = "no_match"
        elif match is None:
            report["name_lookup"] = "ambiguous"
        elif not worms.get(str(match)):
            report["name_lookup"] = "not_in_snapshot"
        else:
            report["name_lookup"] = "matched"
            report.update(_worms_columns("name", str(match), table, worms))
        if retained and report["aphia_lookup"] == "found":
            named = {taxon for candidate in retained for taxon in (candidate, _accepted_id(candidate, worms))}
            report["name_is_table_taxon"] = "yes" if named & {aphia_id, _accepted_id(aphia_id, worms)} else "no"

    report.update(_ecotaxa_columns(row, table, snapshot["ecotaxa"]))
    return report


def rederive(rows: Iterable[Mapping[str, str]], snapshot: Mapping[str, Mapping]) -> list[dict[str, str]]:
    """Compare every row of a taxonomy table with the lineages of a snapshot. No network.

    Args:
        rows: The table, as :func:`read_table` returns it.
        snapshot: A snapshot, as :func:`load_snapshot` returns it.

    Returns:
        One dict per row with the keys ``REPORT_COLUMNS``: the table's lineage and whether the
        proposed label is its deepest rank, then the lineage by AphiaID, by name and by EcoTaxa
        id, each with the ranks on which it differs from the table (empty when they agree).
    """
    return [_row_report(row, snapshot) for row in rows]


def _difference_lines(rows: Sequence[Mapping[str, str]], column: str, compared: str) -> list[str]:
    """Agreement of a set of rows on one ``*_differs`` column, overall and, if they differ, per rank."""
    kinds: dict[str, Counter] = {rank: Counter() for rank in TAXONOMY_RANKS}
    for row in rows:
        for difference in filter(None, row[column].split(";")):
            rank, kind = difference.split(":")
            kinds[rank][kind] += 1
    agreeing = sum(1 for row in rows if not row[column])
    lines = [
        f"  {compared}: {len(rows)}",
        f"  agreeing on every rank: {agreeing}",
        f"  differing on at least one rank: {len(rows) - agreeing}",
    ]
    if agreeing < len(rows):
        lines += [
            f"    {rank}: {sum(kinds[rank].values())} ({kinds[rank]['different']} different, "
            f"{kinds[rank]['not_in_table']} not in the table, {kinds[rank]['only_in_table']} only in the table)"
            for rank in TAXONOMY_RANKS
        ]
    return lines


def _worms_lines(rows: Sequence[Mapping[str, str]], prefix: str, compared: str) -> list[str]:
    """Agreement of the rows a WoRMS record was found for, the label rule and the redirects."""
    off_label = sum(1 for row in rows if norm_name(row["proposed_label"]) != row[f"{prefix}_label"])
    redirected = [row for row in rows if row[f"{prefix}_accepted_id"]]
    # A row agrees with the accepted taxon only where there is one to compare with.
    either = sum(
        1
        for row in rows
        if not row[f"{prefix}_differs"] or (row[f"{prefix}_accepted_id"] and not row[f"{prefix}_accepted_differs"])
    )
    lines = [
        *_difference_lines(rows, f"{prefix}_differs", compared),
        f"  proposed label is not the deepest rank of that lineage: {off_label}",
        f"  rows whose record is not the accepted one and redirects to it: {len(redirected)}",
    ]
    if redirected:
        lines += [
            f"    table agrees with the lineage of the record itself: "
            f"{sum(1 for row in redirected if not row[f'{prefix}_differs'])}",
            f"    table agrees with the lineage of the accepted taxon: "
            f"{sum(1 for row in redirected if not row[f'{prefix}_accepted_differs'])}",
            f"  agreeing on every rank with the record or with the accepted taxon it redirects to: {either}",
        ]
    return lines


def summarize(report: Sequence[Mapping[str, str]]) -> list[str]:
    """The figures of a comparison, as the lines the command prints.

    Args:
        report: The rows :func:`rederive` returns.

    Returns:
        Text lines: the table's own deepest-rank rule, then the agreement with the lineage by
        AphiaID, by name and by EcoTaxa id.
    """
    with_lineage = [row for row in report if row["table_lineage"]]
    lines = [
        "The table's own rule",
        f"  rows: {len(report)}",
        f"  rows with a lineage: {len(with_lineage)}",
        f"  proposed label is not the deepest rank of the row's lineage: "
        f"{sum(1 for row in with_lineage if row['label_is_deepest'] == 'no')}",
    ]

    with_id = [row for row in report if row["aphia_ID"]]
    lookups = Counter(row["aphia_lookup"] for row in with_id)
    unknown_ids = sorted({row["aphia_ID"] for row in with_id if row["aphia_lookup"] == "unknown_to_worms"}, key=int)
    lines += [
        "",
        "Lineage by AphiaID (WoRMS classification of aphia_ID)",
        f"  rows with an AphiaID: {len(with_id)} ({len({row['aphia_ID'] for row in with_id})} distinct ids)",
        f"  AphiaIDs WoRMS does not know: {len(unknown_ids)} ({lookups['unknown_to_worms']} rows)"
        + (f": {', '.join(unknown_ids)}" if unknown_ids else ""),
        f"  rows whose AphiaID is not in the snapshot: {lookups['not_in_snapshot']}",
        f"  rows whose aphia_ID is not a number: {lookups['not_a_number']}",
        *_worms_lines([row for row in with_id if row["aphia_lookup"] == "found"], "aphia", "rows compared"),
    ]

    named = [row for row in report if row["name_lookup"]]
    lookups = Counter(row["name_lookup"] for row in named)
    matched = [row for row in named if row["name_lookup"] == "matched"]
    ambiguous = [row for row in named if row["name_lookup"] == "ambiguous"]
    lines += [
        "",
        "Lineage by name (WoRMS name matcher on Raw_Labels as written, exact matches only)",
        f"  rows with a name: {len(named)} ({len({lookup_name(row) for row in named})} distinct names)",
        f"  not in the snapshot: {lookups['not_in_snapshot']}",
        f"  no exact match: {lookups['no_match']}",
        f"  ambiguous (several exact matches, the name alone does not decide): {len(ambiguous)}",
        f"    the row's AphiaID is one of the candidates: {sum(1 for row in ambiguous if row['name_is_table_taxon'] == 'yes')}",
        f"  matched to one record: {len(matched)}",
        f"    the record is the row's AphiaID or its accepted taxon: "
        f"{sum(1 for row in matched if row['name_is_table_taxon'] == 'yes')}",
        f"    the row has no lineage in the table (not compared): {sum(1 for row in matched if not row['table_lineage'])}",
        f"  rows with a lineage whose name has no exact match or is ambiguous: "
        f"{sum(1 for row in with_lineage if row['name_lookup'] in ('no_match', 'ambiguous'))}",
        *_worms_lines([row for row in matched if row["table_lineage"]], "name", "rows compared (matched, with a lineage)"),
    ]

    with_taxon = [row for row in report if row["ecotaxa_ID"]]
    lookups = Counter(row["ecotaxa_lookup"] for row in with_taxon)
    cited = {taxon_id for row in with_taxon for taxon_id in row["ecotaxa_ID"].split(";")}
    known = {taxon.split("=")[0] for row in with_taxon for taxon in filter(None, row["ecotaxa_taxa"].split(";"))}
    lines += [
        "",
        "Lineage by EcoTaxa id (ecotaxa_ID, used only when EcoTaxa knows the id as the row's own taxon)",
        f"  rows with an ecotaxa_ID: {len(with_taxon)} ({len(cited)} distinct ids)",
        f"  distinct ids EcoTaxa knows: {len(known)}",
        f"  rows whose ids are not in the snapshot: {lookups['not_in_snapshot']}",
        f"  rows none of whose ids EcoTaxa knows: {lookups['unknown_to_ecotaxa']}",
        f"  rows whose ids name other taxa than the row's: {lookups['other_taxon']}",
        *_difference_lines(
            [row for row in with_taxon if row["ecotaxa_lookup"] == "matched"],
            "ecotaxa_differs",
            "rows compared (the id names the row's taxon)",
        ),
    ]
    return lines


def write_rows_csv(report: Sequence[Mapping[str, str]], path: Path) -> Path:
    """Write the per-row comparison as CSV, in table order.

    Args:
        report: The rows :func:`rederive` returns.
        path: Destination file.

    Returns:
        The path written.
    """
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)
    return Path(path)


# ── CLI ────────────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None, session: requests.Session | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Command line, ``sys.argv[1:]`` when ``None``.
        session: Session ``--refresh-snapshot`` queries the services on; a new one by default.

    Returns:
        ``0`` when the report was printed; ``2`` when the table or the snapshot cannot be used,
        or a service failed, in which case no snapshot is written.
    """
    parser = argparse.ArgumentParser(
        description="Re-derive lineages from WoRMS and EcoTaxa and report how far a taxonomy table agrees with them.",
        epilog="The table is only read. Without --refresh-snapshot nothing is fetched.",
    )
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE_PATH, help="taxonomy table to compare (never written)")
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT_PATH, help="snapshot of the service answers")
    parser.add_argument(
        "--refresh-snapshot",
        action="store_true",
        help="query WoRMS and EcoTaxa for --table and rewrite --snapshot first (network, takes a while)",
    )
    parser.add_argument("--rows-csv", type=Path, default=None, help="also write the per-row comparison to this CSV")
    parser.add_argument("--quiet", action="store_true", help="log warnings only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(levelname)s %(message)s")

    try:
        outputs = [args.rows_csv, args.snapshot if args.refresh_snapshot else None]
        if any(output is not None and output.resolve() == args.table.resolve() for output in outputs):
            raise InputError("an output path names the taxonomy table, which this tool never writes")
        rows = read_table(args.table)
        if args.refresh_snapshot:
            write_snapshot(build_snapshot(args.table, session or new_session()), args.snapshot)
        snapshot = load_snapshot(args.snapshot)
        provenance = snapshot["provenance"]
        table_sha256 = hashlib.sha256(args.table.read_bytes()).hexdigest()
        report = rederive(rows, snapshot)
        print(f"Taxonomy table: {args.table.name} ({len(rows)} rows, sha256 {table_sha256[:12]})")
        print(f"Snapshot: {args.snapshot.name}, WoRMS and EcoTaxa as of {provenance['generated_utc']}")
        if provenance["taxonomy_csv_sha256"] != table_sha256:
            print(f"  taken for another table ({provenance['taxonomy_csv']}, sha256 {provenance['taxonomy_csv_sha256'][:12]})")
        print()
        print("\n".join(summarize(report)))
        if args.rows_csv is not None:
            write_rows_csv(report, args.rows_csv)
            print(f"\nPer-row comparison written to {args.rows_csv}")
    except (ServiceError, InputError, OSError, UnicodeError, csv.Error, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
