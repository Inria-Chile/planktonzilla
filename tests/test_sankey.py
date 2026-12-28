"""
(c) Inria

Network-free tests for the pz_sankey generator (planktonzilla/planktonzilla_dataset/sankey.py).

Everything here exercises the pure data core — domain derivation, the non-living-at-Domain
rule, ribbon construction and template assembly — against a hand-built fixture with
hand-computed expectations, plus a smoke pass over the real bundled taxonomy CSV. Nothing
touches the network: ``fetch_fonts`` / ``fetch_logo`` are never called, and ``scan_dataset``
only ever reads Parquet shards written under ``tmp_path``.

The scan tests are about what a count costs. A shard of the published dataset is half a
gigabyte of images followed by a few kilobytes of labels, so they serve local shards the way
a remote store serves them, keep every byte range that is asked of it, and check that none
touches an image.

The pass over the real CSV also pins the ribbons that skip a rank. There were none until
the team's manual curation of 2026-12-12 (KI-33); ``RIBBONS_WITH_A_HOLE`` lists the ones
there are now, and says what the page does with them.
"""

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=False,
)

import csv
import json
import logging
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import datasets
import fsspec
import huggingface_hub
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fsspec.spec import AbstractBufferedFile, AbstractFileSystem

from planktonzilla.planktonzilla_dataset import sankey as sk

RANKS = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]


def _row(dataset, proposed_label, root_class, **ranks):
    r = {"Dataset": dataset, "proposed_label": proposed_label, "root_class": root_class}
    for rk in RANKS:
        r[rk] = ranks.get(rk, "")
    return r


# Fixture: a species-level living label, a genus-level living label that STOPS at Genus, a
# bacterium (a second domain), and two non-living labels — spread over two source datasets.
ROWS = [
    _row(
        "whoi",
        "calanus finmarchicus",
        "living",
        Kingdom="animalia",
        Phylum="arthropoda",
        Class="hexanauplia",
        Order="calanoida",
        Family="calanidae",
        Genus="calanus",
        Species="finmarchicus",
    ),
    _row(
        "whoi",
        "chaetoceros",
        "living",
        Kingdom="chromista",
        Phylum="ochrophyta",
        Class="bacillariophyceae",
        Order="chaetocerotanae",
        Family="chaetocerotaceae",
        Genus="chaetoceros",
    ),
    _row("zooscan", "trichodesmium", "living", Kingdom="bacteria", Phylum="cyanobacteria", Genus="trichodesmium"),
    _row("whoi", "detritus", "detritus"),
    _row("zooscan", "bubble", "artefact"),
]

COUNTS = Counter(
    {
        ("whoi", "calanus finmarchicus", "living"): 100,
        ("whoi", "chaetoceros", "living"): 50,
        ("zooscan", "trichodesmium", "living"): 7,
        ("whoi", "detritus", "detritus"): 1000,
        ("zooscan", "bubble", "artefact"): 3,
    }
)

IMG, MAP = sk.COLUMNS.__len__(), sk.COLUMNS.__len__() + 1


def _decode(payload, ribbon):
    """Turn one encoded ribbon back into its list of column values ('' where absent)."""
    return [("" if ribbon[c] == sk.ABSENT else payload["vocab"][c][ribbon[c]]) for c in range(len(sk.COLUMNS))]


def _paths(payload):
    return {tuple(_decode(payload, r)): (r[IMG], r[MAP]) for r in payload["ribbons"]}


# --------------------------------------------------------------------------- columns
def test_columns_match_the_specified_order():
    assert [k for k, _ in sk.COLUMNS] == [
        "dataset",
        "root_class",
        "domain",
        "kingdom",
        "phylum",
        "class",
        "order",
        "family",
        "genus",
        "species",
    ]
    assert sk.COLUMNS[sk.DOMAIN_COL][0] == "domain"


# --------------------------------------------------------------------------- domain
def test_domain_is_derived_from_kingdom():
    assert sk.domain_of("animalia", "x") == "Eukaryota"
    assert sk.domain_of("chromista", "x") == "Eukaryota"
    assert sk.domain_of("protozoa", "x") == "Eukaryota"
    assert sk.domain_of("plantae", "x") == "Eukaryota"
    assert sk.domain_of("bacteria", "x") == "Bacteria"
    assert sk.domain_of("archaea", "x") == "Archaea"


def test_domain_falls_back_to_the_label_then_to_unclassified():
    # A living row with no Kingdom that names its domain outright is taken at its word …
    assert sk.domain_of("", "Eukaryota") == "Eukaryota"
    # … but one that does not is reported honestly rather than guessed into Eukaryota.
    assert sk.domain_of("", "zooplankton") == sk.UNCLASSIFIED
    assert sk.domain_of("", "") == sk.UNCLASSIFIED
    # An unfamiliar kingdom is surfaced, never silently dropped.
    assert sk.domain_of("fictitia", "x") == "Fictitia"


# --------------------------------------------------------------------------- the spec rule
def test_non_living_puts_proposed_label_at_the_domain_column_and_stops():
    payload = sk.build_ribbons(ROWS, COUNTS)
    paths = _paths(payload)

    detritus = [p for p in paths if p[1] == "Detritus"]
    assert len(detritus) == 1
    p = detritus[0]
    assert p[:3] == ("whoi", "Detritus", "Detritus")  # proposed_label sits AT Domain
    assert all(v == "" for v in p[3:])  # and nothing continues past it

    artefact = next(p for p in paths if p[1] == "Artefact")
    assert artefact[:3] == ("zooscan", "Artefact", "Bubble")
    assert all(v == "" for v in artefact[3:])


def test_living_rows_carry_a_real_domain_then_the_ranks():
    paths = _paths(sk.build_ribbons(ROWS, COUNTS))
    calanus = next(p for p in paths if p[-1].startswith("Calanus"))
    assert calanus == (
        "whoi",
        "Living",
        "Eukaryota",
        "Animalia",
        "Arthropoda",
        "Hexanauplia",
        "Calanoida",
        "Calanidae",
        "Calanus",
        "Calanus finmarchicus",
    )


def test_a_ribbon_ends_at_the_deepest_rank_the_taxonomy_fills():
    """No '(blank)' sink: a genus-level label simply stops after Genus."""
    paths = _paths(sk.build_ribbons(ROWS, COUNTS))
    chaeto = next(p for p in paths if p[8] == "Chaetoceros")
    assert chaeto[8] == "Chaetoceros"
    assert chaeto[9] == ""  # Species is absent, not blank-filled


def test_a_rank_gap_is_encoded_as_absent_in_the_middle_of_a_ribbon():
    """A blank rank above a filled one becomes ``ABSENT`` in place: nothing raises, nothing shifts.

    The bundled taxonomy has such rows since the team's manual curation of 2026-12-12 (KI-33),
    and the last section of this file pins which. This is the generator's side of it, on one
    row built by hand: the fixture's Chaetoceros lineage with its Order left out, which is
    the commonest of the real gaps. The slot of the blank rank is ``ABSENT``, the ranks on
    either side keep their own columns, no placeholder is invented for the empty column, and
    the ribbon carries its full weight.
    """
    row = _row(
        "whoi",
        "chaetoceros",
        "living",
        Kingdom="chromista",
        Phylum="ochrophyta",
        Class="bacillariophyceae",
        Family="chaetocerotaceae",
        Genus="chaetoceros",
    )
    payload = sk.build_ribbons([row], Counter({("whoi", "chaetoceros", "living"): 50}))

    (ribbon,) = payload["ribbons"]
    order = [key for key, _ in sk.COLUMNS].index("order")
    assert ribbon[order] == sk.ABSENT  # the gap, in the middle of the path
    assert ribbon[order - 1] != sk.ABSENT and ribbon[order + 1] != sk.ABSENT  # Class before it, Family after it
    assert _decode(payload, ribbon) == [
        "whoi",
        "Living",
        "Eukaryota",
        "Chromista",
        "Ochrophyta",
        "Bacillariophyceae",
        "",
        "Chaetocerotaceae",
        "Chaetoceros",
        "",
    ]
    assert payload["vocab"][order] == []  # no "(blank)" node stands in for the missing Order
    assert (ribbon[IMG], ribbon[MAP]) == (50, 1)


def test_bacteria_reach_the_domain_column_as_their_own_domain():
    paths = _paths(sk.build_ribbons(ROWS, COUNTS))
    tricho = next(p for p in paths if p[3] == "Bacteria")
    assert tricho[2] == "Bacteria"  # Domain
    assert tricho[3] == "Bacteria"  # Kingdom (the CSV's five-kingdom scheme)
    assert tricho[4] == "Cyanobacteria"


# --------------------------------------------------------------------------- species identity
def test_species_is_rendered_as_a_binomial():
    ranks = ["Animalia", "Arthropoda", "Hexanauplia", "Calanoida", "Calanidae", "Calanus", "Finmarchicus"]
    assert sk._binomial(list(ranks))[-1] == "Calanus finmarchicus"


def test_a_shared_epithet_under_two_genera_stays_two_distinct_species():
    """A node is keyed by (column, value), so a bare epithet would merge unrelated species."""
    rows = [
        _row("a", "chaetoceros socialis", "living", Kingdom="chromista", Genus="chaetoceros", Species="socialis"),
        _row("a", "parvicorbicula socialis", "living", Kingdom="chromista", Genus="parvicorbicula", Species="socialis"),
    ]
    payload = sk.build_ribbons(rows, Counter())
    species = {p[9] for p in _paths(payload)}
    assert species == {"Chaetoceros socialis", "Parvicorbicula socialis"}


def test_a_species_without_a_genus_keeps_its_own_value():
    assert sk._binomial(["Chromista", "", "", "", "", "", "Mirabilis"])[-1] == "Mirabilis"


# --------------------------------------------------------------------------- weights
def test_ribbon_weights_conserve_both_the_image_counts_and_the_mappings():
    payload = sk.build_ribbons(ROWS, COUNTS)
    assert payload["meta"]["total_images"] == sum(COUNTS.values()) == 1160
    assert payload["meta"]["total_mappings"] == len(ROWS) == 5
    assert sum(r[IMG] for r in payload["ribbons"]) == 1160
    assert sum(r[MAP] for r in payload["ribbons"]) == 5


def test_rows_sharing_a_path_are_merged_into_one_ribbon():
    """Two raw labels routed to the same class collapse to a single ribbon of weight 2."""
    rows = [
        _row("whoi", "detritus", "detritus"),
        _row("whoi", "detritus", "detritus"),
    ]
    payload = sk.build_ribbons(rows, Counter({("whoi", "detritus", "detritus"): 9}))
    assert len(payload["ribbons"]) == 1
    assert payload["ribbons"][0][IMG] == 9
    assert payload["ribbons"][0][MAP] == 2


def test_a_class_with_no_images_still_appears_with_a_mapping_weight():
    payload = sk.build_ribbons(ROWS, Counter())
    assert payload["meta"]["total_images"] == 0
    assert payload["meta"]["total_mappings"] == 5
    assert payload["meta"]["samples_available"] is False
    assert len(payload["ribbons"]) == 5


def test_counts_with_no_taxonomy_row_are_skipped_not_crashed():
    payload = sk.build_ribbons(ROWS, COUNTS + Counter({("whoi", "ghost label", "living"): 42}))
    assert payload["meta"]["total_images"] == 1160  # the orphan is not silently folded in
    assert not any("Ghost" in v for col in payload["vocab"] for v in col)


# --------------------------------------------------------------------------- payload shape
def test_every_ribbon_index_resolves_inside_its_column_vocabulary():
    payload = sk.build_ribbons(ROWS, COUNTS)
    for ribbon in payload["ribbons"]:
        assert len(ribbon) == len(sk.COLUMNS) + 2
        for col in range(len(sk.COLUMNS)):
            idx = ribbon[col]
            assert idx == sk.ABSENT or 0 <= idx < len(payload["vocab"][col])


def test_meta_reports_the_column_cardinalities():
    payload = sk.build_ribbons(ROWS, COUNTS)
    assert payload["meta"]["column_cardinality"] == [len(v) for v in payload["vocab"]]
    assert payload["meta"]["n_datasets"] == 2
    assert payload["meta"]["n_ribbons"] == len(payload["ribbons"])


# --------------------------------------------------------------------------- assembly
def test_assemble_substitutes_every_placeholder():
    html = sk.assemble("<style>__FONTS__</style><img src='__LOGO_B64__'><script>__PAYLOAD__</script>", {"a": 1}, "FF", "LL")
    assert not any(p in html for p in sk.PLACEHOLDERS)
    assert "FF" in html and "LL" in html and '{"a":1}' in html


def test_assemble_defangs_a_closing_script_tag_in_the_data():
    html = sk.assemble("__FONTS__|__LOGO_B64__|__PAYLOAD__", {"x": "</script><b>"}, "", "")
    assert "</script>" not in html
    assert "<\\/script>" in html


def test_the_shipped_template_carries_every_placeholder():
    text = sk.TEMPLATE_PATH.read_text(encoding="utf-8")
    for placeholder in sk.PLACEHOLDERS:
        assert placeholder in text, placeholder


def test_the_shipped_template_wires_all_three_exports():
    """SVG and PNG are images of the view; Mermaid is the same graph as `sankey-beta` text."""
    text = sk.TEMPLATE_PATH.read_text(encoding="utf-8")
    for element in ('id="export"', 'id="exportPng"', 'id="exportMermaid"'):
        assert element in text, element
    assert "sankey-beta" in text  # the Mermaid diagram keyword the export emits


# --------------------------------------------------------------------------- dataset naming
def test_assemble_prints_the_bare_dataset_name_and_the_full_repo_id():
    html = sk.assemble("<title>__DATASET_NAME__</title><p>__DATASET_REPO__</p>", {}, "", "", "org/plankton-9K")
    assert "<title>plankton-9K</title>" in html
    assert "<p>org/plankton-9K</p>" in html


def test_assemble_links_the_repo_id_to_the_dataset_on_the_hub():
    html = sk.assemble('<a href="__DATASET_URL__">__DATASET_REPO__</a>', {}, "", "", "org/plankton-9K")
    assert html == '<a href="https://huggingface.co/datasets/org/plankton-9K">org/plankton-9K</a>'


def test_dataset_url_passes_an_absolute_url_through_untouched():
    assert sk.dataset_url("https://example.org/data/plankton") == "https://example.org/data/plankton"
    assert sk.dataset_url("org/plankton-9K") == "https://huggingface.co/datasets/org/plankton-9K"


def test_assemble_accepts_a_dataset_name_with_no_org():
    html = sk.assemble("__DATASET_NAME__|__DATASET_REPO__", {}, "", "", "plankton-9K")
    assert html == "plankton-9K|plankton-9K"


def test_assemble_escapes_the_dataset_so_it_cannot_inject_markup():
    html = sk.assemble("<title>__DATASET_NAME__</title><p>__DATASET_REPO__</p>", {}, "", "", '<b onclick="x">')
    assert "<b onclick=" not in html
    assert html.count("&lt;b onclick=&quot;x&quot;&gt;") == 2


def test_assemble_defaults_to_the_published_planktonzilla_dataset():
    html = sk.assemble("__DATASET_REPO__", {}, "", "")
    assert html == sk.DEFAULT_PLANKTONZILLA_DATASET_REPO_ID


def test_a_dataset_name_inside_the_payload_is_never_treated_as_a_placeholder():
    # The payload lands last, so data that happens to spell a placeholder stays literal.
    html = sk.assemble("__PAYLOAD__ __DATASET_NAME__", {"d": "__DATASET_NAME__"}, "", "", "org/real")
    assert html == '{"d":"__DATASET_NAME__"} real'


# --------------------------------------------------------------------------- provenance
def test_provenance_stamps_the_build_time_in_utc_to_the_second():
    stamp = sk.provenance("org/plankton-9K", offline=True)["generated_at"]
    parsed = datetime.fromisoformat(stamp)
    assert stamp.endswith("Z") and "T" in stamp
    assert parsed.tzinfo is not None and parsed.utcoffset().total_seconds() == 0
    assert parsed.microsecond == 0


def test_provenance_never_reaches_the_hub_when_the_version_is_pinned_or_offline(monkeypatch):
    def explode(repo_id):
        raise AssertionError("the Hub must not be consulted here")

    monkeypatch.setattr(sk, "fetch_dataset_metadata", explode)
    assert sk.provenance("org/plankton-9K", version="v1.2")["dataset_version"] == "v1.2"
    assert sk.provenance("org/plankton-9K", offline=True)["dataset_version"] == ""


def test_provenance_carries_the_hub_version_revision_and_modified_date(monkeypatch):
    monkeypatch.setattr(
        sk,
        "fetch_dataset_metadata",
        lambda repo_id: {"version": "b204961", "revision": "b204961" + "f" * 33, "modified": "2026-07-27"},
    )
    meta = sk.provenance("org/plankton-9K")
    assert meta["dataset_version"] == "b204961"
    assert meta["dataset_revision"].startswith("b204961")
    assert meta["dataset_modified"] == "2026-07-27"


def test_provenance_degrades_to_blanks_when_the_hub_is_unreachable(monkeypatch):
    monkeypatch.setattr(sk, "fetch_dataset_metadata", lambda repo_id: {})
    meta = sk.provenance("org/plankton-9K")
    assert meta["dataset_version"] == meta["dataset_revision"] == meta["dataset_modified"] == ""
    assert meta["generated_at"]  # the build stamp is local, so it survives a dead Hub


def test_provenance_asks_the_hub_about_the_revision_the_page_is_built_from(monkeypatch):
    """A page counted at one commit and stamped with the version of the branch head names the wrong data."""
    asked = []

    def metadata(repo_id, revision=None):
        asked.append((repo_id, revision))
        return {"version": "7fd542e", "revision": "7fd542e" + "f" * 33, "modified": "2026-08-01"}

    monkeypatch.setattr(sk, "fetch_dataset_metadata", metadata)
    meta = sk.provenance("org/plankton-9K", revision="7fd542e")

    assert asked == [("org/plankton-9K", "7fd542e")]
    assert meta["dataset_version"] == "7fd542e"


def test_hub_metadata_is_that_of_the_revision_asked_for(monkeypatch):
    """The Hub answers for the branch head unless told otherwise: the version, sha and date must follow the revision."""
    commits = {None: ("f" * 40, datetime(2026, 8, 1)), "7fd542e": ("7fd542e" + "0" * 33, datetime(2026, 6, 15))}

    class Hub:
        def dataset_info(self, repo_id, revision=None):
            sha, written = commits[revision]
            return SimpleNamespace(sha=sha, card_data=None, last_modified=written)

        def list_repo_refs(self, repo_id, repo_type):
            return SimpleNamespace(tags=[])

    monkeypatch.setattr(huggingface_hub, "HfApi", Hub)

    pinned = sk.fetch_dataset_metadata("org/plankton-9K", revision="7fd542e")
    assert pinned == {"version": "7fd542e", "revision": "7fd542e" + "0" * 33, "modified": "2026-06-15"}
    assert sk.fetch_dataset_metadata("org/plankton-9K")["revision"] == "f" * 40


def _args(**kw):
    return sk._build_parser().parse_args([f"--{k.replace('_', '-')}={v}" for k, v in kw.items()])


def test_resolve_dataset_name_prefers_the_explicit_name_then_the_scanned_repo():
    assert sk.resolve_dataset_name(_args(dataset_name="org/explicit", dataset_repo="org/scanned")) == "org/explicit"
    assert sk.resolve_dataset_name(_args(dataset_repo="org/scanned")) == "org/scanned"
    assert sk.resolve_dataset_name(_args()) == sk.DEFAULT_PLANKTONZILLA_DATASET_REPO_ID


# --------------------------------------------------------------------------- dataset scan
# What two shards hold, with the dirt a count has to see through: case and padding in the label,
# padding in the other two columns, and a row with no label at all.
SHARD_ROWS = (
    [
        ("whoi", "Calanus finmarchicus", "living"),
        ("whoi", "Calanus finmarchicus", "living"),
        ("whoi", " calanus FINMARCHICUS ", "living"),
        ("whoi", "detritus", "detritus"),
        ("whoi", "detritus", "detritus "),
        ("zooscan", None, "artefact"),
        ("zooscan", "Trichodesmium", "living"),
    ],
    [
        ("zooscan", "Trichodesmium", "living"),
        (" zooscan", "bubble", "artefact"),
        ("whoi", "Calanus finmarchicus", "living"),
        ("whoi", "Chaetoceros", "living"),
        ("whoi", "Chaetoceros", "living"),
    ],
)
SHARD_COUNTS = Counter(
    {
        ("whoi", "calanus finmarchicus", "living"): 4,
        ("whoi", "detritus", "detritus"): 2,
        ("zooscan", "", "artefact"): 1,
        ("zooscan", "trichodesmium", "living"): 2,
        ("zooscan", "bubble", "artefact"): 1,
        ("whoi", "chaetoceros", "living"): 2,
    }
)


def _write_shards(directory, without=()):
    """Write ``SHARD_ROWS`` laid out like the published shards: the image first, the labels after it, three row groups."""
    paths = []
    for number, rows in enumerate(SHARD_ROWS):
        pixels = random.Random(number)
        columns = {
            "image": [{"bytes": pixels.randbytes(64), "path": f"{number}-{index}.jpg"} for index in range(len(rows))],
            "dataset": [dataset for dataset, _, _ in rows],
            "original_label": [f"raw label {index % 3}" for index in range(len(rows))],
            "proposed_label": [label for _, label, _ in rows],
            "plankton": [root_class.strip() == "living" for _, _, root_class in rows],
            "root_class": [root_class for _, _, root_class in rows],
            "Latitude": [float(index) for index in range(len(rows))],
        }
        path = directory / "data" / f"train-{number:05d}-of-{len(SHARD_ROWS):05d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.table({name: values for name, values in columns.items() if name not in without})
        pq.write_table(table, path, row_group_size=-(-len(rows) // 3))
        paths.append(path)
    return paths


def _chunks(shard, wanted):
    """Return the byte range of every column chunk of ``shard`` whose top-level column ``wanted`` accepts."""
    metadata = pq.read_metadata(shard)
    ranges = []
    for group in range(metadata.num_row_groups):
        for index in range(metadata.num_columns):
            chunk = metadata.row_group(group).column(index)
            if wanted(chunk.path_in_schema.split(".")[0]):
                start = chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
                ranges.append((start, start + chunk.total_compressed_size))
    return ranges


def _footer(shard):
    """Return the byte range of the footer of ``shard``: the file metadata, their length and the closing magic."""
    size = shard.stat().st_size
    with shard.open("rb") as handle:
        handle.seek(size - 8)
        length = int.from_bytes(handle.read(4), "little")
    return (size - 8 - length, size)


@pytest.fixture()
def store():
    """Serve local files the way a remote store does, by byte range, and keep every range that is asked for.

    The files it opens are fsspec's buffered files, the class a file of the Hub is too, so a reader
    that lets fsspec read ahead is seen here asking for the bytes that follow the ones it wanted.
    ``outage`` holds the errors the next requests end in.
    """
    asked: list[tuple[str, int, int]] = []
    outage: list[Exception] = []

    class RangeFile(AbstractBufferedFile):
        def _fetch_range(self, start, end):
            asked.append((self.path, start, end))
            if outage:
                raise outage.pop()
            with open(self.path, "rb") as handle:
                handle.seek(start)
                return handle.read(end - start)

    class RangeStore(AbstractFileSystem):
        protocol = "pzranges"
        cachable = False

        def info(self, path, **kwargs):
            path = self._strip_protocol(path)
            return {"name": path, "size": Path(path).stat().st_size, "type": "file"}

        def _open(self, path, mode="rb", **kwargs):
            return RangeFile(self, path, mode=mode, **kwargs)

    fsspec.register_implementation(RangeStore.protocol, RangeStore, clobber=True)
    return SimpleNamespace(asked=asked, outage=outage, url=lambda shard: f"{RangeStore.protocol}://{shard}")


def _resolve_to(monkeypatch, urls):
    """Have ``datasets`` resolve any repo to ``urls``, as it resolves a Hub repo to its ``hf://`` shards."""
    resolved = []

    def load_dataset_builder(repo_id, revision=None):
        resolved.append((repo_id, revision))
        return SimpleNamespace(name="parquet", config=SimpleNamespace(data_files={"train": list(urls)}))

    monkeypatch.setattr(datasets, "load_dataset_builder", load_dataset_builder)
    return resolved


def _served_by(store, tmp_path, monkeypatch):
    """Write the shards, put them behind ``store`` and return their paths."""
    shards = _write_shards(tmp_path)
    _resolve_to(monkeypatch, [store.url(shard) for shard in shards])
    return shards


def test_a_scan_of_a_local_dataset_counts_every_row_of_every_shard_by_normalised_class(tmp_path, monkeypatch):
    """A shard left out, or one class split in two by the case of its label, moves every number built on the counts."""
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    _write_shards(tmp_path / "dataset")

    assert sk.scan_dataset(str(tmp_path / "dataset"), workers=4) == SHARD_COUNTS


def test_a_scan_asks_the_store_for_the_footer_and_its_three_columns_and_for_no_byte_of_an_image(tmp_path, monkeypatch, store):
    """Reading ahead, or leaving the footer and the gaps between columns to pyarrow, is what downloads the images."""
    shards = _served_by(store, tmp_path, monkeypatch)

    assert sk.scan_dataset("org/plankton-9K", workers=2) == SHARD_COUNTS

    for shard in shards:
        asked = [(start, end) for path, start, end in store.asked if path == str(shard)]
        images = _chunks(shard, lambda column: column == "image")
        counted = [_footer(shard), *_chunks(shard, lambda column: column in sk.SCAN_COLUMNS)]
        assert asked and len(images) == 6, "nothing went through the store, or the shard has no image to avoid"
        assert not [
            (request, image) for request in asked for image in images if request[0] < image[1] and image[0] < request[1]
        ]
        assert all(any(low <= start and end <= high for low, high in counted) for start, end in asked)


def test_the_bytes_a_scan_says_it_read_are_the_bytes_it_asked_the_store_for(tmp_path, monkeypatch, store, caplog):
    """The last line of a scan is how a user sees that no image came down: it has to be the figure of the reads."""
    caplog.set_level(logging.INFO, logger=sk.logger.name)
    shards = _served_by(store, tmp_path, monkeypatch)

    sk.scan_dataset("org/plankton-9K", workers=1)

    asked = sum(end - start for _, start, end in store.asked)
    held = sum(shard.stat().st_size for shard in shards)
    assert f"read {asked:,} bytes of the {held:,} the shards hold" in caplog.text


def test_a_shard_the_store_fails_to_serve_once_is_read_again(tmp_path, monkeypatch, store):
    """A scan of the published dataset is three thousand requests: one dropped connection must not cost the whole count."""
    monkeypatch.setattr(sk.time, "sleep", lambda seconds: None)
    _served_by(store, tmp_path, monkeypatch)
    store.outage.append(ConnectionResetError("the store hung up"))

    assert sk.scan_dataset("org/plankton-9K", workers=1) == SHARD_COUNTS
    assert store.outage == []


def test_a_shard_the_store_never_serves_stops_the_scan_and_is_named(tmp_path, monkeypatch, store):
    """Counts that miss a shard look like any other counts: the scan has to fail, and say which shard it could not read."""
    monkeypatch.setattr(sk.time, "sleep", lambda seconds: None)
    _served_by(store, tmp_path, monkeypatch)
    store.outage.extend(ConnectionResetError("the store hung up") for _ in range(100))

    with pytest.raises(RuntimeError, match=r"failed to read shard 0 of 'org/plankton-9K'.*the store hung up"):
        sk.scan_dataset("org/plankton-9K", workers=1, retries=2)


def test_a_shard_without_one_of_the_three_columns_fails_the_scan_at_once_and_names_the_column(tmp_path, monkeypatch):
    """A dataset built before the taxonomy has no root_class: no retry adds it, and twenty seconds of them hide the reason."""

    def tried_again(seconds):
        raise AssertionError("a shard that cannot be counted was tried again")

    monkeypatch.setattr(sk.time, "sleep", tried_again)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    _write_shards(tmp_path / "dataset", without=("root_class",))

    with pytest.raises(ValueError, match=r"has no column \['root_class'\]"):
        sk.scan_dataset(str(tmp_path / "dataset"), workers=2)


def test_a_dataset_that_is_not_stored_as_parquet_is_refused_with_the_reason(tmp_path, monkeypatch):
    """Only Parquet lets a count skip the images: another format must be turned down by name, not fail in a reader."""
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset" / "train.csv").write_text("dataset,proposed_label,root_class\nwhoi,detritus,detritus\n")

    with pytest.raises(ValueError, match=r"no train split stored as Parquet.*'csv'"):
        sk.scan_dataset(str(tmp_path / "dataset"), workers=1)


def test_a_scan_resolves_its_shards_at_the_revision_it_is_given(tmp_path, monkeypatch, store):
    """Without the revision a recount of the paper's dataset counts whatever the default branch holds that day."""
    shards = _write_shards(tmp_path)
    resolved = _resolve_to(monkeypatch, [store.url(shard) for shard in shards])

    sk.scan_dataset("org/plankton-9K", workers=1, revision="7fd542e")
    sk.scan_dataset("org/plankton-9K", workers=1)

    assert resolved == [("org/plankton-9K", "7fd542e"), ("org/plankton-9K", None)]


def test_the_revision_option_reaches_the_scan_and_is_the_default_branch_when_absent(monkeypatch):
    """An option the parser accepts and the scan never sees would pin nothing, without a word."""
    scans = []

    def scan(repo_id, workers, retries=4, revision=None):
        scans.append((repo_id, revision))
        return Counter()

    monkeypatch.setattr(sk, "scan_dataset", scan)
    sk.resolve_counts(_args(dataset_repo="org/plankton-9K", revision="7fd542e"))
    sk.resolve_counts(_args(dataset_repo="org/plankton-9K"))

    assert scans == [("org/plankton-9K", "7fd542e"), ("org/plankton-9K", None)]


def test_the_cli_scans_a_dataset_and_saves_counts_that_read_back_the_same(tmp_path, monkeypatch):
    """`--dataset-repo ... --save-samples` is the documented recount: what it writes is what samples.json is compared with."""
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    _write_shards(tmp_path / "dataset")
    taxonomy, saved, page = tmp_path / "taxonomy.csv", tmp_path / "samples.json", tmp_path / "flow.html"
    with taxonomy.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ROWS[0]))
        writer.writeheader()
        writer.writerows(ROWS)

    arguments = ["--csv", taxonomy, "--dataset-repo", tmp_path / "dataset", "--save-samples", saved, "--out", page]
    assert sk.main([*map(str, arguments), "--no-assets"]) == 0

    assert sk.load_sample_counts(saved) == SHARD_COUNTS
    assert json.loads(saved.read_text(encoding="utf-8"))["counts"][0] == {
        "dataset": "whoi",
        "proposed_label": "detritus",
        "root_class": "detritus",
        "n": 2,
    }
    assert page.exists()


# --------------------------------------------------------------------------- real CSV
def _real_rows():
    with open(sk.DEFAULT_TAXONOMY_CSV_FILENAME, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# The ribbons of the bundled taxonomy that skip a column, which is new with the team's manual
# curation of 2026-12-12 (KI-33): {(the taxon the ribbon ends at, the columns it skips): how
# many ribbons}. A ribbon is one (dataset, root_class, lineage) path, so the number is the
# number of source datasets whose rows take that path. 38 ribbons under 22 lineages, where
# there were none before the curation.
#
# The rows behind them are the 49 rows, under 23 labels, that tests/test_taxonomy_known_issues.py
# pins as the known issue KI-36. The two views differ by one label: the tara_pacific_bongo row
# labelled `chaetoceros inter. calothrix` has the lineage of the genus Chaetoceros, so it
# travels in that dataset's Chaetoceros ribbon. 28 of the 38 ribbons skip the Order above the
# family Chaetocerotaceae (Chaetoceros and Bacteriastrum).
#
# The key is the name a ribbon ends at and not its whole lineage: re-spelling a higher rank
# leaves the pin alone, while filling or emptying a slot does not. The pin sees what the page
# draws, and the generator takes the lineage of a label from the FIRST row that carries it, so
# a gap on a later row of a label that the first row does not have would not show here. No
# label has two lineages on the curated table of 2026-12-12, and the row-by-row pin of KI-36 is
# the one that would see it.
RIBBONS_WITH_A_HOLE = {
    ("Azadinium caudatum", ("Order",)): 1,
    ("Bacteriastrum", ("Order",)): 5,
    ("Branchiostoma lanceolatum", ("Order",)): 1,
    ("Chaetoceros", ("Order",)): 8,
    ("Chaetoceros affinis", ("Order",)): 1,
    ("Chaetoceros anastomosans", ("Order",)): 1,
    ("Chaetoceros dadayi", ("Order",)): 1,
    ("Chaetoceros danicus", ("Order",)): 2,
    ("Chaetoceros decipiens", ("Order",)): 1,
    ("Chaetoceros didymus", ("Order",)): 1,
    ("Chaetoceros diversus", ("Order",)): 1,
    ("Chaetoceros peruvianus", ("Order",)): 4,
    ("Chaetoceros protuberans", ("Order",)): 1,
    ("Chaetoceros socialis", ("Order",)): 1,
    ("Chaetoceros tortissimus", ("Order",)): 1,
    ("Katablepharis remigera", ("Class", "Order")): 2,
    ("Levanderina fissa", ("Order", "Family")): 1,
    ("Lithoptera", ("Order", "Family")): 1,
    ("Mediopyxis", ("Class", "Order", "Family")): 1,
    ("Pseliodinium fusus", ("Class", "Order", "Family")): 1,
    ("Pseudochattonella farcimen", ("Family",)): 1,
    ("Sticholonche", ("Family",)): 1,
}


def _skipped_columns(path):
    """The labels of the columns a decoded path leaves empty before its deepest filled one; `()` when it has no hole."""
    filled = [col for col in range(sk.DOMAIN_COL, len(sk.COLUMNS)) if path[col]]
    return tuple(sk.COLUMNS[col][1] for col in range(sk.DOMAIN_COL, filled[-1]) if not path[col]) if filled else ()


def test_the_bundled_taxonomy_builds_a_consistent_payload():
    """The real table builds, keeps the non-living rule, and has exactly the pinned ribbons with a hole.

    Until the team's manual curation of 2026-12-12 (KI-33) this test asserted that no ribbon
    resumes after it stops: "a hole would silently skip a rank". That is no longer what the
    table says. 49 of its rows now leave a rank blank above a populated one (KI-36), and they
    make 38 ribbons that skip a column. The assertion that there is no hole was therefore
    replaced by a pin of the holes there are; every other assertion is what it was.

    A hole is not an error, either for the generator or for the page. ``build_ribbons`` writes
    ``ABSENT`` for an empty slot wherever it sits
    (``test_a_rank_gap_is_encoded_as_absent_in_the_middle_of_a_ribbon``). The page
    (``buildGraph`` in templates/sankey_flow.html) strings each ribbon through its FILLED
    slots only, so a ribbon with a hole is drawn as one link from the last filled column
    before the hole straight to the first one after it. The skipped column gets no node from
    that ribbon, and no weight is lost or invented; the Mermaid export writes the same links.
    What a hole costs is the reading: the diagram shows Chaetocerotaceae hanging directly off
    Bacillariophyceae, for instance, with no order between them.

    The pin is exact in both directions. A new ribbon with a hole turns this red, and so does
    a hole that was closed, or only partly filled.
    """
    payload = sk.build_ribbons(_real_rows(), Counter())
    paths = [_decode(payload, r) for r in payload["ribbons"]]
    assert len(paths) > 500

    holes = Counter()
    mappings_through_a_hole = 0
    for ribbon, path in zip(payload["ribbons"], paths, strict=True):
        # The spec's rule holds for every non-living row in the real CSV.
        if path[1].lower() != "living":
            assert path[sk.DOMAIN_COL], path
            assert all(v == "" for v in path[sk.DOMAIN_COL + 1 :]), path
        skipped = _skipped_columns(path)
        if skipped:
            deepest = next(v for v in reversed(path) if v)
            holes[(deepest, skipped)] += 1
            mappings_through_a_hole += ribbon[MAP]

    # Changed by the curation: this was `assert all(v == "" for v in values[first_gap:])` on every path, that is,
    # no hole anywhere. It is now exactly these holes: 38 ribbons under 22 lineages, carrying the 49 rows of KI-36.
    assert dict(holes) == RIBBONS_WITH_A_HOLE
    assert (len(holes), sum(holes.values()), mappings_through_a_hole) == (22, 38, 49)


def test_the_domain_column_mixes_real_domains_and_non_living_labels():
    payload = sk.build_ribbons(_real_rows(), Counter())
    domains = set(payload["vocab"][sk.DOMAIN_COL])
    assert {"Eukaryota", "Bacteria"} <= domains
    assert {"Detritus", "Fiber"} <= domains  # non-living proposed_labels share the column


def test_the_real_payload_is_json_serialisable_and_round_trips():
    payload = sk.build_ribbons(_real_rows(), Counter())
    assert json.loads(json.dumps(payload))["meta"]["n_ribbons"] == payload["meta"]["n_ribbons"]
