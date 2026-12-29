"""
(c) Inria

Section 2.1, Table 1, Table 4 and Table 8 of the paper, and the counts of section 2.2: what the
published composite contains, computed from its metadata and laid beside what the paper prints.

Every function takes the table of :func:`planktonzilla.paper.metadata.class_counts` (one row
per distinct label of every source, with its number of images), which is enough for all of them
except :func:`metadata_coverage`, :func:`temperature_values` and :func:`schema`, which read the
metadata copy itself.
:func:`differences` lists every place where a value of the paper and the measured one disagree,
with both values; :func:`write_report` writes it with the rest.

Definitions the paper leaves open, settled against its own numbers:

- **Classes of a source (Table 1)** are its distinct *original* labels over all its images,
  plankton or not. That reproduces the paper's column for fourteen of the fifteen sources; the
  fifteenth, FlowCAMNet, is printed with 141K images and 38 classes where the published dataset
  has 301,247 and 93 (see :mod:`planktonzilla.paper.reference`).
- **Plankton classes (section 2.1)**, of the composite or of one source, are the distinct
  lineages of its plankton images — the ranks a label has, Kingdom to Species, joined — which is
  the class of the experiments. A plankton image with no rank at all has no lineage and belongs
  to no class. The published dataset has 516 of them, under four labels of three sources, where
  the paper says a label without a lineage "only occurred for non-plankton samples"; they are
  counted apart (``plankton_images_without_lineage`` for the composite,
  ``plankton_samples_without_lineage`` for a source) and are never one more class.
- **Taxa of a rank (section 2.2)** are the distinct lineages down to that rank, so two species
  that share an epithet under different genera stay two.
- **A printed count** (:func:`humanize`) has three significant figures, K below a million and M
  from there, and no trailing zero. This one rule gives every cell of the Images column of
  Table 1 and Table 8 ("7.41M", "634K", "77.3K", "6.4K") and the "17.4M" of the text. A measured
  count is compared with the paper's in that form, since the paper gives no more digits; the
  3,749,405 plankton images are 3.75M by it, where the paper says 3.74M.
- **Imaging systems** are the distinct instruments Table 1 gives the sources present: twelve
  for the fifteen sources (IFCB three times, ZooScan twice), where the text says thirteen. The
  dataset card on the Hub names thirteen for the same sources; that count is reported beside
  (``imaging_systems_hub_card``), as it is the one published place where thirteen can be found.
- **The licence of a source** is compared between Table 8 and what the repository records for it
  (``DATASET_LICENSES``, which mirrors its importer config), letter case aside. The published
  data has no licence column. The dataset repository on the Hub states a licence per source
  twice (as read at revision 7fd542ef): its LICENSE.md, which agrees with ``DATASET_LICENSES``
  for all fifteen, and the table of its card, which still shows the values of Table 8. So this
  is a comparison of declarations, not a measurement.
- **The licence of the aggregate** (Appendix D) is compared with the one its dataset card
  declares (:data:`planktonzilla.paper.reference.HUB_CARD_LICENSE`): two declarations again.
- **Taxonomic coverage at Species** of the five sources for which section 2.2 says it is zero
  (:func:`species_coverage`) is that of equation 5 as
  :func:`planktonzilla.paper.diversity.diversity_long` computes it: of the plankton images of
  a source that have a lineage, the share that has a species.
"""

from __future__ import annotations

import os
from decimal import Decimal, InvalidOperation
from pathlib import Path

import polars as pl

from planktonzilla.paper import diversity, reference
from planktonzilla.paper.constants import RANKS, SOURCE_BY_KEY, SOURCES
from planktonzilla.paper.metadata import IMAGE_COLUMN, rank_value, read_info, scan_metadata, with_lineage
from planktonzilla.planktonzilla_dataset.constants import DATASET_LICENSES
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

# The features of Table 4, in its order, with the type it prints.
TABLE_4: tuple[tuple[str, str], ...] = (
    ("image", "image"),
    ("dataset", "string"),
    ("original_label", "string"),
    ("original_path", "string"),
    *((rank, "string") for rank in RANKS),
    ("proposed_label", "string"),
    ("plankton", "bool"),
    ("root_class", "string"),
    ("qualifier", "string"),
    ("Latitude", "float32"),
    ("Longitude", "float32"),
    ("Depth_min", "float32"),
    ("Depth_max", "float32"),
    ("Temperature", "float32"),
    ("Humidity", "float32"),
    ("ObjID", "string"),
)

# The type names of Table 4 and the polars type a metadata copy has for each.
TABLE_4_TYPES = {"string": "String", "bool": "Boolean", "float32": "Float32"}

# "Geo-environmental variables (longitude, latitude, minimum depth, maximum depth, temperature,
# and salinity)": the columns that hold them. The sixth is named Humidity in the dataset and in
# Table 4; the text calls it salinity.
GEO_ENVIRONMENTAL_COLUMNS = ("Latitude", "Longitude", "Depth_min", "Depth_max", "Temperature", "Humidity")

# The column a variable of that sentence would have, under the name the sentence gives it.
TEXT_VARIABLE_COLUMNS = {
    "longitude": "Longitude",
    "latitude": "Latitude",
    "minimum depth": "Depth_min",
    "maximum depth": "Depth_max",
    "temperature": "Temperature",
    "salinity": "Salinity",
}

# The names the temperature column has: that of the published dataset, which the paper analyses
# and which holds the IFCB instrument's readings, and that of a build, which holds water temperature.
TEMPERATURE_COLUMNS = ("Temperature", "water_temperature")


def temperature_column(names) -> str | None:
    """Which of :data:`TEMPERATURE_COLUMNS` is among ``names``, or None."""
    return next((column for column in TEMPERATURE_COLUMNS if column in names), None)


# Where the importer configs are, in a checkout and in an installed wheel alike (pyproject.toml
# ships ``configs`` beside the package).
IMPORT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "dataset_import"

# The two outcomes of the rule of section 2.1 for a label without any rank (:func:`proposed_label_rule`).
NO_LINEAGE_KEPT = "no lineage, original label"
NO_LINEAGE_RENAMED = "no lineage, another label"

# What the temperature column of a build holds (:func:`schema`).
WATER_TEMPERATURE_NOTE = "Named water_temperature: the water temperature each source records, where it records one."

# What the two columns that are filled for WHOI alone hold (:func:`schema`, :func:`differences`).
HUMIDITY_MOVED_NOTE = "No column here: it is the humidity inside the instrument, kept as custom_metadata.instrument_humidity."
IFCB_READINGS_NOTE = (
    "Filled for the WHOI images only, from the `Temp Humidity` line of the header of each IFCB sample bin: "
    "readings the instrument records with the bin."
)

# What the dataset repository on the Hub says of the licence of the aggregate, beside the value of its card
# (reference.HUB_CARD_LICENSE): the section "Licensing" of the card and LICENSE.md, as read at revision 7fd542ef.
AGGREGATE_LICENSE_NOTE = (
    "The card and the LICENSE.md beside it give the aggregate no single licence: every image keeps the licence of its "
    "source, the project's own contributions are under CC BY 4.0 and, by LICENSE.md, the compilation under CC0 1.0."
)

_UNITS = {"K": 1_000, "M": 1_000_000}


def humanize(count: int) -> str:
    """Write a count the way the paper does: ``7.41M``, ``634K``, ``77.3K``, ``6.4K``, ``17.4M``.

    Three significant figures, halves rounded up; thousands as K below one million and millions
    as M from there; trailing zeros dropped. The count is rounded before its unit is chosen, so
    that 999,600 is ``1M`` and not ``1000K``. A count below 1,000 is written in full. The paper
    has no unit above M, so a billion is ``1000M``.
    """
    count = int(count)
    if count < 0:
        raise ValueError(f"A count cannot be negative: {count}.")
    if count < 1_000:
        return str(count)
    step = 10 ** (len(str(count)) - 3)
    rounded = (count + step // 2) // step * step  # integers: no float can put a half on the wrong side
    suffix = "M" if rounded >= _UNITS["M"] else "K"
    whole, rest = divmod(rounded, _UNITS[suffix])
    decimals = str(rest).zfill(len(str(_UNITS[suffix])) - 1).rstrip("0")
    return f"{whole}.{decimals}{suffix}" if decimals else f"{whole}{suffix}"


def printed_count(text: str) -> int:
    """The number a printed count stands for: ``7.41M`` -> 7,410,000, ``634K`` -> 634,000.

    The inverse of :func:`humanize` up to its rounding; it is what lets the printed column of
    Table 1 be summed.
    """
    stripped = text.strip()
    unit = _UNITS.get(stripped[-1:].upper())
    digits = stripped[:-1] if unit else stripped
    try:
        value = Decimal(digits) * (unit or 1)
    except InvalidOperation:
        raise ValueError(f"Not a printed count: {text!r} (expected a number with an optional K or M, like 7.41M).") from None
    if value < 0 or value != value.to_integral_value():
        raise ValueError(f"Not a printed count: {text!r} (it does not stand for a whole, non-negative number).")
    return int(value)


def _normalized(counts: pl.DataFrame) -> pl.DataFrame:
    """``counts`` with empty rank cells read as missing and the plankton flag never null."""
    return counts.with_columns([rank_value(rank) for rank in RANKS]).with_columns(pl.col("plankton").fill_null(False))


def importer_source_urls() -> dict[str, str]:
    """``source_url`` of the importer config of every source, by dataset key.

    A source whose config cannot be read (the package installed without its ``configs``) is
    left out; nothing here needs the address, it is only printed beside the paper's.
    """
    import yaml

    urls = {}
    for source in SOURCES:
        path = IMPORT_CONFIG_DIR / f"{source.import_config}.yaml"
        try:
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as error:
            logger.warning(f"No source address for {source.key}: {path} could not be read ({error}).")
            continue
        url = config.get("source_url") if isinstance(config, dict) else None
        if url:
            urls[source.key] = str(url).strip()
    return urls


def source_table(counts: pl.DataFrame) -> pl.DataFrame:
    """Table 1 and Table 8: one row per source, measured, with the paper's row beside it.

    Returns:
        The paper's fifteen sources in the order of Table 1, then any other source present.
        Measured: ``dataset`` (the key), ``name``, ``instrument``, ``samples``,
        ``samples_printed`` (the count written as in Table 1), ``classes`` (distinct original
        labels), ``plankton_samples``, ``plankton_classes`` (distinct lineages of its plankton
        images) and ``plankton_samples_without_lineage`` (plankton images with no rank, which
        are in no class). Declared by the repository: ``license`` and ``license_url``
        (``DATASET_LICENSES``), ``host`` and ``source_url`` (its importer config). The paper's:
        ``paper_samples``, ``paper_classes``, ``paper_license`` and ``paper_url`` (null for a
        source the paper does not have). ``samples_match``, ``classes_match`` and
        ``license_match`` say whether the two agree (samples in their printed form, licences
        letter case aside); null where there is nothing to compare. The fourteen columns the
        table has always had come first, in their order.
    """
    frame = with_lineage(_normalized(counts))
    in_a_class = pl.col("plankton") & (pl.col("lineage") != "")
    measured = frame.group_by("dataset").agg(
        pl.col("n").sum().alias("samples"),
        pl.col("original_label").n_unique().alias("classes"),
        pl.col("n").filter(pl.col("plankton")).sum().alias("plankton_samples"),
        pl.col("lineage").filter(in_a_class).n_unique().alias("plankton_classes"),
        pl.col("n").filter(pl.col("plankton") & (pl.col("lineage") == "")).sum().alias("plankton_samples_without_lineage"),
    )
    by_key = {row["dataset"]: row for row in measured.iter_rows(named=True)}
    urls = importer_source_urls()

    order = [source.key for source in SOURCES if source.key in by_key]
    order += sorted(key for key in by_key if key not in SOURCE_BY_KEY)
    rows = []
    for key in order:
        source = SOURCE_BY_KEY.get(key)
        paper_samples, paper_classes, paper_license = reference.TABLE_1.get(key, (None, None, None))
        license_ = DATASET_LICENSES.get(key, {}).get("license")
        printed = humanize(by_key[key]["samples"])
        rows.append(
            {
                "dataset": key,
                "name": source.name if source else key,
                "instrument": source.instrument if source else None,
                "samples": by_key[key]["samples"],
                "samples_printed": printed,
                "classes": by_key[key]["classes"],
                "plankton_samples": by_key[key]["plankton_samples"],
                "plankton_classes": by_key[key]["plankton_classes"],
                "license": license_,
                "license_url": DATASET_LICENSES.get(key, {}).get("license_url"),
                "host": source.host if source else None,
                "paper_samples": paper_samples,
                "paper_classes": paper_classes,
                "paper_license": paper_license,
                "plankton_samples_without_lineage": by_key[key]["plankton_samples_without_lineage"],
                "source_url": urls.get(key),
                "paper_url": reference.TABLE_8_URLS.get(key),
                "samples_match": None if paper_samples is None else printed == paper_samples,
                "classes_match": None if paper_classes is None else by_key[key]["classes"] == paper_classes,
                "license_match": None
                if paper_license is None or license_ is None
                else license_.lower() == paper_license.lower(),
            }
        )
    schema_ = {
        "dataset": pl.String,
        "name": pl.String,
        "instrument": pl.String,
        "samples": pl.Int64,
        "samples_printed": pl.String,
        "classes": pl.Int64,
        "plankton_samples": pl.Int64,
        "plankton_classes": pl.Int64,
        "license": pl.String,
        "license_url": pl.String,
        "host": pl.String,
        "paper_samples": pl.String,
        "paper_classes": pl.Int64,
        "paper_license": pl.String,
        "plankton_samples_without_lineage": pl.Int64,
        "source_url": pl.String,
        "paper_url": pl.String,
        "samples_match": pl.Boolean,
        "classes_match": pl.Boolean,
        "license_match": pl.Boolean,
    }
    return pl.DataFrame(rows, schema=schema_)


def taxa_per_rank(counts: pl.DataFrame) -> pl.DataFrame:
    """Section 2.2: the taxa of the plankton images at each rank, and how far labels reach.

    Returns:
        One row per rank with ``taxa`` (distinct lineages down to the rank), ``values``
        (distinct values of the rank column, which is smaller where a name recurs under two
        parents), ``samples`` and ``share`` (plankton images that have the rank, and their
        share of all plankton images), ``deepest_samples`` and ``deepest_share`` (those for
        which it is the last rank they have) and ``paper_taxa``.
    """
    plankton = _normalized(counts).filter(pl.col("plankton"))
    total = int(plankton["n"].sum())
    depth = pl.sum_horizontal([pl.col(rank).is_not_null().cast(pl.Int32) for rank in RANKS])
    plankton = plankton.with_columns(depth.alias("depth"))

    rows = []
    for index, rank in enumerate(RANKS):
        present = plankton.filter(pl.col(rank).is_not_null())
        lineage = pl.concat_str([pl.col(name) for name in RANKS[: index + 1]], separator=" ", ignore_nulls=True)
        samples = int(present["n"].sum())
        deepest = int(plankton.filter((pl.col("depth") == index + 1) & pl.col(rank).is_not_null())["n"].sum())
        rows.append(
            {
                "rank": rank,
                "taxa": present.select(lineage.n_unique()).item() if present.height else 0,
                "values": present[rank].n_unique() if present.height else 0,
                "samples": samples,
                "share": samples / total if total else 0.0,
                "deepest_samples": deepest,
                "deepest_share": deepest / total if total else 0.0,
                "paper_taxa": reference.TAXA_PER_RANK.get(rank),
            }
        )
    return pl.DataFrame(rows)


def species_coverage(counts: pl.DataFrame) -> pl.DataFrame:
    """Section 2.2: the taxonomic coverage at Species of the five sources for which the paper says it is zero.

    "ISIISNet, Jedi System/Oceans_CPICS, SYKE ZooScan2024, PlanktonSet 1.0 and ZooCAMNet exhibit
    little to no species-level diversity. This is further confirmed by their taxonomic
    coverage, which is zero at the species rank."

    Returns:
        One row per source of :data:`planktonzilla.paper.reference.ZERO_SPECIES_COVERAGE` that
        has plankton images with a lineage in ``counts``, in the order of that sentence:
        ``dataset``, ``name``, ``samples`` (those images), ``samples_at_species`` (those of
        them that have a species), ``coverage`` (equation 5: the second over the first), and
        ``paper_low`` and ``paper_high``, the values that the colour of the source's cell in
        the coverage panel of the paper's Figure 2 stands for
        (:func:`planktonzilla.paper.diversity.figure2_cell`).
    """
    long = diversity.diversity_long(counts, datasets=reference.ZERO_SPECIES_COVERAGE, ranks=("Species",))
    rows = []
    for row in long.filter(pl.col("samples") > 0).iter_rows(named=True):
        _, _, low, high = diversity.figure2_cell("coverage", row["dataset"], "Species")
        rows.append(
            {
                "dataset": row["dataset"],
                "name": SOURCE_BY_KEY[row["dataset"]].name,
                "samples": row["samples"],
                "samples_at_species": row["samples_at_rank"],
                "coverage": row["coverage"],
                "paper_low": low,
                "paper_high": high,
            }
        )
    types = {"dataset": pl.String, "name": pl.String, "samples": pl.Int64, "samples_at_species": pl.Int64}
    return pl.DataFrame(rows, schema={**types, **dict.fromkeys(("coverage", "paper_low", "paper_high"), pl.Float64)})


def root_classes(counts: pl.DataFrame) -> pl.DataFrame:
    """Section 2.1: what the images are, by ``root_class``.

    "The remaining samples correspond to non-plankton observations, including detritus ...,
    inert material ..., and imaging artifacts".

    Returns:
        One row per root class, largest first: ``root_class``, ``images``, ``share`` (of all
        images), ``plankton_images`` and ``non_plankton_images`` (``living`` holds both: an
        organism that is not plankton, a fish egg mass for instance, is living) and ``labels``
        (distinct original labels of a source).
    """
    frame = _normalized(counts)
    total = int(frame["n"].sum())
    return (
        frame.group_by("root_class")
        .agg(
            pl.col("n").sum().alias("images"),
            pl.col("n").filter(pl.col("plankton")).sum().alias("plankton_images"),
            pl.col("n").filter(~pl.col("plankton")).sum().alias("non_plankton_images"),
            pl.struct("dataset", "original_label").n_unique().alias("labels"),
        )
        .with_columns((pl.col("images") / total if total else pl.lit(0.0)).alias("share"))
        .select("root_class", "images", "share", "plankton_images", "non_plankton_images", "labels")
        .sort("images", "root_class", descending=[True, False])
    )


def plankton_labels_without_lineage(counts: pl.DataFrame) -> pl.DataFrame:
    """The plankton labels that have no rank at all: ``dataset``, ``original_label``, ``proposed_label``, ``images``.

    They are the labels the rule of section 2.1 says do not exist ("which only occurred for
    non-plankton samples"), and the images that no plankton class holds.
    """
    frame = with_lineage(_normalized(counts))
    return (
        frame.filter(pl.col("plankton") & (pl.col("lineage") == ""))
        .group_by("dataset", "original_label", "proposed_label")
        .agg(pl.col("n").sum().alias("images"))
        .sort("dataset", "original_label", "proposed_label")
    )


def headline(counts: pl.DataFrame) -> dict[str, object]:
    """The counts of the abstract and of section 2.1, measured.

    Returns:
        ``images``; ``source_datasets``; ``imaging_systems`` (distinct instruments Table 1
        gives the sources present) and ``imaging_systems_hub_card`` (distinct imaging systems
        the dataset card gives them); ``plankton_images`` and ``plankton_images_with_lineage``;
        ``plankton_classes`` (distinct non-empty lineages) and ``plankton_proposed_labels``
        (distinct proposed labels of the plankton images, another reading of "classes");
        ``plankton_images_without_lineage`` and ``plankton_labels_without_lineage`` (the
        images that are in no class, and their labels); ``species_level_classes``;
        ``species_level_share`` and ``genus_level_share`` (plankton images whose label ends
        at Species, at Genus) and ``genus_reached_share`` (those that have a genus, whether or
        not they go on to a species); ``non_plankton_images``, ``non_plankton_by_root_class``
        and ``images_by_root_class``; ``printed_samples_sum`` (what the Images column of the
        paper's Table 1 adds up to).
    """
    frame = with_lineage(_normalized(counts))
    plankton = frame.filter(pl.col("plankton"))
    without_lineage = plankton.filter(pl.col("lineage") == "")
    with_lineage_ = plankton.filter(pl.col("lineage") != "")
    ranks = taxa_per_rank(counts)
    by_rank = {row["rank"]: row for row in ranks.iter_rows(named=True)}
    sources = frame["dataset"].unique().to_list()
    instruments = {SOURCE_BY_KEY[key].instrument for key in sources if key in SOURCE_BY_KEY}
    card_systems = {reference.HUB_CARD_IMAGING_SYSTEMS[key] for key in sources if key in reference.HUB_CARD_IMAGING_SYSTEMS}
    other = frame.filter(~pl.col("plankton")).group_by("root_class").agg(pl.col("n").sum()).sort("n", descending=True)
    return {
        "images": int(frame["n"].sum()),
        "source_datasets": len(sources),
        "imaging_systems": len(instruments),
        "imaging_systems_hub_card": len(card_systems),
        "plankton_images": int(plankton["n"].sum()),
        "plankton_images_with_lineage": int(with_lineage_["n"].sum()),
        "plankton_classes": with_lineage_["lineage"].n_unique(),
        "plankton_proposed_labels": plankton["proposed_label"].n_unique(),
        "plankton_images_without_lineage": int(without_lineage["n"].sum()),
        "plankton_labels_without_lineage": plankton_labels_without_lineage(counts).height,
        "species_level_classes": by_rank["Species"]["taxa"],
        "species_level_share": by_rank["Species"]["deepest_share"],
        "genus_level_share": by_rank["Genus"]["deepest_share"],
        "genus_reached_share": by_rank["Genus"]["share"],
        "non_plankton_images": int(frame.filter(~pl.col("plankton"))["n"].sum()),
        "non_plankton_by_root_class": {str(name): int(n) for name, n in other.iter_rows()},
        "images_by_root_class": {
            str(row["root_class"]): int(row["images"]) for row in root_classes(counts).iter_rows(named=True)
        },
        "printed_samples_sum": sum(printed_count(samples) for samples, _, _ in reference.TABLE_1.values()),
    }


def proposed_label_rule(counts: pl.DataFrame) -> pl.DataFrame:
    """Check the rule of section 2.1 for the proposed label.

    "When a valid lineage was found, the proposed label corresponded to the deepest valid
    taxonomic rank; otherwise, the original annotation was retained, which only occurred for
    non-plankton samples."

    Returns:
        Labels and images per (``plankton``, ``rule``), ``rule`` being how the proposed label
        relates to the lineage: ``deepest rank`` (the value of the last rank), ``binomial``
        (genus and epithet, for a label that reaches Species) or ``other`` (a lineage, and a
        proposed label that is neither); and for a label without any rank, how it relates to
        the original annotation: :data:`NO_LINEAGE_KEPT` (it is that annotation, character for
        character, which is what the rule says of all of them) or :data:`NO_LINEAGE_RENAMED`
        (it is something else). A label is an original label of a source, counted once
        however many rows of ``counts`` it has.
    """
    frame = _normalized(counts)
    deepest = pl.coalesce([pl.col(rank) for rank in reversed(RANKS)])
    binomial = pl.concat_str([pl.col("Genus"), pl.col("Species")], separator=" ", ignore_nulls=False)
    no_lineage = pl.col("Kingdom").is_null() & deepest.is_null()
    rule = (
        # A proposed label that is missing is not the annotation either: the comparison is null, and the next branch takes it.
        pl.when(no_lineage & (pl.col("proposed_label") == pl.col("original_label")))
        .then(pl.lit(NO_LINEAGE_KEPT))
        .when(no_lineage)
        .then(pl.lit(NO_LINEAGE_RENAMED))
        .when(pl.col("Species").is_not_null() & (pl.col("proposed_label") == binomial))
        .then(pl.lit("binomial"))
        .when(pl.col("proposed_label") == deepest)
        .then(pl.lit("deepest rank"))
        .otherwise(pl.lit("other"))
    )
    return (
        frame.with_columns(rule.alias("rule"))
        .group_by("plankton", "rule")
        .agg(pl.struct("dataset", "original_label").n_unique().alias("labels"), pl.col("n").sum().alias("images"))
        .sort("plankton", "rule", descending=[True, False])
    )


def renamed_without_lineage(counts: pl.DataFrame) -> pl.DataFrame:
    """The proposed labels given, in place of their annotation, to labels that have no rank at all.

    Section 2.1 says that a label without a valid lineage kept its original annotation. Many
    did not: annotations that mean the same thing (out of focus, detritus, marine snow, anything
    else) were given one name, and a few were given a name no other of them has.

    Returns:
        ``proposed_label``, ``labels`` (the original labels of a source that were given it),
        ``images`` and ``plankton_images`` (those of them flagged as plankton); most images
        first.
    """
    frame = with_lineage(_normalized(counts))
    return (
        frame.filter((pl.col("lineage") == "") & (pl.col("proposed_label") != pl.col("original_label")).fill_null(True))
        .group_by("proposed_label")
        .agg(
            pl.struct("dataset", "original_label").n_unique().alias("labels"),
            pl.col("n").sum().alias("images"),
            pl.col("n").filter(pl.col("plankton")).sum().alias("plankton_images"),
        )
        .sort("images", "proposed_label", descending=[True, False])
    )


def metadata_coverage(metadata: str | os.PathLike | pl.LazyFrame) -> pl.DataFrame:
    """Share of the images of each source that carry each geo-environmental variable.

    Section 2.1: the variables "were collected when publicly accessible ... Metadata
    availability varied across sources". One row per source, in the order of Table 1, with
    ``samples`` and one column per variable (and ``timestamp`` and ``ObjID`` when the dataset
    has them) holding the share of images with a usable value; a last row ``(all)`` for the
    composite.

    Usable means a finite number, or a non-empty string. A count of non-null values would be
    wrong here: the composite stores a missing float as NaN for some sources (every coordinate
    of PlanktoScope, 31% of those of GlobalUVP5Net) and as null for others.
    """
    frame = scan_metadata(metadata) if not isinstance(metadata, pl.LazyFrame) else metadata
    dtypes = dict(frame.collect_schema().items())
    temperature = temperature_column(dtypes)
    variables = [temperature if name == "Temperature" else name for name in GEO_ENVIRONMENTAL_COLUMNS]
    columns = [name for name in (*variables, "timestamp", "ObjID") if name in dtypes]

    def usable(name: str) -> pl.Expr:
        column = pl.col(name)
        if dtypes[name].is_float():
            return column.is_finite().fill_null(False)
        if dtypes[name] == pl.String:
            return column.is_not_null() & (column.str.strip_chars() != "")
        return column.is_not_null()

    aggregates = [pl.len().alias("samples"), *[usable(name).mean().alias(name) for name in columns]]
    per_source = frame.group_by("dataset").agg(aggregates).collect()
    overall = frame.select(aggregates).collect().with_columns(pl.lit("(all)").alias("dataset"))

    position = {source.key: index for index, source in enumerate(SOURCES)}
    per_source = per_source.sort(
        pl.col("dataset").replace_strict(position, default=len(position), return_dtype=pl.Int64), "dataset"
    )
    return pl.concat([per_source, overall.select(per_source.columns)], how="vertical_relaxed")


def temperature_values(metadata: str | os.PathLike | pl.LazyFrame) -> dict[str, object]:
    """The finite values of the temperature column: how many, of which sources, and their range.

    Table 4 calls the column, ``Temperature``, the water temperature at the sampling location. A
    reader can judge that from the range: sea water does not reach the values the published
    column holds. A copy of a build has ``water_temperature`` instead, which is read the same way.

    Returns:
        ``images`` (rows with a finite value; 0 when the copy has no such column), ``sources``
        (the datasets they belong to, sorted), ``min`` and ``max`` (None without a value).
    """
    frame = scan_metadata(metadata) if not isinstance(metadata, pl.LazyFrame) else metadata
    column = temperature_column(frame.collect_schema().names())
    if column is None:
        return {"images": 0, "sources": [], "min": None, "max": None}
    finite = frame.filter(pl.col(column).is_finite())  # neither null nor NaN: the composite stores both
    row = finite.select(
        pl.len().alias("images"),
        pl.col("dataset").unique().sort().implode().alias("sources"),  # one row, whatever the number of sources
        pl.col(column).min().alias("min"),
        pl.col(column).max().alias("max"),
    ).collect()
    return {"images": int(row["images"][0]), "sources": row["sources"][0].to_list(), "min": row["min"][0], "max": row["max"][0]}


def schema(metadata_dir: str | os.PathLike) -> pl.DataFrame:
    """Table 4 checked against the columns the published dataset has.

    Returns:
        One row per feature, Table 4's first and in its order, then the published columns it
        does not list: ``feature``, ``paper_type`` (null for a column Table 4 does not list),
        ``published_type`` (null for a feature the dataset does not have; ``image`` is not part
        of a metadata copy and is reported as such), ``matches`` (the published column has the
        type Table 4 prints; null where one of the two is missing or is the image) and
        ``note``.
    """
    info = read_info(metadata_dir)
    published = {name: str(dtype) for name, dtype in scan_metadata(metadata_dir).collect_schema().items()}
    published.pop("row_idx", None)
    temperature = temperature_column(published)
    rows = []
    for feature, paper_type in TABLE_4:
        if feature == IMAGE_COLUMN:
            rows.append(
                {
                    "feature": feature,
                    "paper_type": paper_type,
                    "published_type": "image (not in the metadata copy)",
                    "matches": None,
                    "note": "",
                }
            )
            continue
        note = ""
        column = temperature if feature == "Temperature" and temperature else feature
        if feature == "Humidity":
            readings = IFCB_READINGS_NOTE if feature in published else HUMIDITY_MOVED_NOTE
            note = f"The sixth geo-environmental variable; the text of section 2.1 calls it salinity. {readings}"
        elif column == "water_temperature":
            note = f'Table 4 describes it as "{reference.TABLE_4_TEMPERATURE}". {WATER_TEMPERATURE_NOTE}'
        elif feature == "Temperature":
            note = f'Table 4 describes it as "{reference.TABLE_4_TEMPERATURE}". {IFCB_READINGS_NOTE}'
        elif feature not in published:
            note = "Not in the published dataset."
        rows.append(
            {
                "feature": feature,
                "paper_type": paper_type,
                "published_type": published.get(column),
                "matches": published[column] == TABLE_4_TYPES.get(paper_type) if column in published else None,
                "note": note,
            }
        )
    listed = {feature for feature, _ in TABLE_4}
    rows += [
        {"feature": name, "paper_type": None, "published_type": published[name], "matches": None, "note": "Not in Table 4."}
        for name in info.columns
        if name not in listed and name != temperature and name in published
    ]
    schema_ = {
        "feature": pl.String,
        "paper_type": pl.String,
        "published_type": pl.String,
        "matches": pl.Boolean,
        "note": pl.String,
    }
    return pl.DataFrame(rows, schema=schema_)


def _coverage_text(row: dict) -> str:
    """A row of :func:`species_coverage` as text: ``0.0204 (4,827 of 236,945)``."""
    return f"{row['coverage']:.4f} ({row['samples_at_species']:,} of {row['samples']:,})"


def _ordinal(number: int) -> str:
    """``1`` -> ``1st``, ``8`` -> ``8th``."""
    suffix = "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def differences(counts: pl.DataFrame, *, metadata_dir: str | os.PathLike | None = None) -> pl.DataFrame:
    """Every place where a value of the paper and the measured one disagree, with both.

    Each row is the outcome of a comparison made here: a value that agrees with the paper's
    gives no row. Most are made on ``counts``. Three are there whatever the table: the licence
    of the aggregate, compared between the paper and the dataset card; the sixth
    geo-environmental variable, compared between the text and the columns of Table 4 (those of
    the metadata copy when ``metadata_dir`` is given); and, unless the copy is a build's (which
    has ``water_temperature``), what ``Temperature`` holds, compared
    between Table 4 and the code that fills the column (with the values of the metadata copy
    when there is one). Counts the paper prints rounded (17.4M,
    3.74M, the Images column) are compared in that form, and "about 6%" and "approximately 30%"
    are not compared at all: the report gives the measured shares beside them.

    Args:
        counts: The table of :func:`planktonzilla.paper.metadata.class_counts`.
        metadata_dir: The metadata copy ``counts`` came from. When given, Table 4 is compared
            with the published columns too.

    Returns:
        ``element`` (where in the paper), ``quantity``, ``paper``, ``measured`` and ``note``,
        all text. For a licence or an address, "measured" is what is declared: by the
        repository for a source, by the dataset card on the Hub for the aggregate.
    """
    rows: list[dict[str, str]] = []

    def add(element: str, quantity: str, paper: object, measured: object, note: str = "") -> None:
        rows.append({"element": element, "quantity": quantity, "paper": str(paper), "measured": str(measured), "note": note})

    numbers = headline(counts)
    paper = reference.HEADLINE
    sources = source_table(counts)
    ranks = {row["rank"]: row for row in taxa_per_rank(counts).iter_rows(named=True)}

    if humanize(numbers["images"]) != paper["images"]:
        add("Abstract, section 2.1", "images", paper["images"], f"{numbers['images']:,} ({humanize(numbers['images'])})")
    if numbers["source_datasets"] != paper["source_datasets"]:
        add("Abstract, section 2.1", "source datasets", paper["source_datasets"], numbers["source_datasets"])
    if numbers["imaging_systems"] != paper["imaging_systems"]:
        add(
            "Abstract, section 1",
            "imaging systems",
            paper["imaging_systems"],
            numbers["imaging_systems"],
            "Measured: the distinct instruments Table 1 gives the sources present. The dataset card on the Hub names "
            f"{numbers['imaging_systems_hub_card']} distinct imaging systems for them.",
        )
    if humanize(numbers["plankton_images"]) != paper["plankton_images"]:
        add(
            "Abstract, section 2.1",
            "plankton images",
            paper["plankton_images"],
            f"{numbers['plankton_images']:,} ({humanize(numbers['plankton_images'])})",
            f"{numbers['plankton_images_with_lineage']:,} of them have a lineage.",
        )
    paper_classes = {paper["plankton_classes"], paper["plankton_classes_in_contributions"]}
    if paper_classes != {numbers["plankton_classes"]}:
        add(
            "Abstract, section 2.1; contributions",
            "plankton classes",
            f"{paper['plankton_classes']}; {paper['plankton_classes_in_contributions']}",
            numbers["plankton_classes"],
            "Measured: the distinct lineages of the plankton images. Their distinct proposed labels are "
            f"{numbers['plankton_proposed_labels']}. The {numbers['plankton_images_without_lineage']:,} plankton images "
            "without any rank are in no class.",
        )
    if numbers["species_level_classes"] != paper["species_level_classes"]:
        add(
            "Abstract, section 2.1",
            "classes identified at species level",
            paper["species_level_classes"],
            numbers["species_level_classes"],
            "Measured: distinct lineages that reach Species. "
            f"The Species column has {ranks['Species']['values']} distinct values.",
        )

    printed_sum = numbers["printed_samples_sum"]
    if humanize(printed_sum) != humanize(numbers["images"]):
        add(
            "Table 1, Table 8",
            "sum of the Images column",
            f"{humanize(printed_sum)} ({printed_sum:,}, the printed values added up)",
            f"{humanize(numbers['images'])} ({numbers['images']:,})",
            f"The text of the paper says {paper['images']}.",
        )
    by_size = sources.sort("samples", descending=True)["dataset"].to_list()
    for row in sources.iter_rows(named=True):
        if row["samples_match"] is False:
            measured_position = by_size.index(row["dataset"]) + 1
            table_position = sources["dataset"].to_list().index(row["dataset"]) + 1
            note = ""
            if measured_position != table_position:
                note = (
                    f"By its measured size it is the {_ordinal(measured_position)} source; Table 1, which is ordered by "
                    f"size, has it {_ordinal(table_position)}."
                )
            add(
                "Table 1, Table 8",
                f"{row['name']}: images",
                row["paper_samples"],
                f"{row['samples_printed']} ({row['samples']:,})",
                note,
            )
        if row["classes_match"] is False:
            add("Table 1, Table 8", f"{row['name']}: classes", row["paper_classes"], row["classes"])
        if row["license_match"] is False:
            add(
                "Table 8",
                f"{row['name']}: licence",
                row["paper_license"],
                row["license"],
                "Measured: what the repository records for the source (DATASET_LICENSES and its importer config).",
            )
        if row["paper_url"] and row["source_url"] and row["paper_url"].rstrip("/") != row["source_url"].rstrip("/"):
            add(
                "Table 8",
                f"{row['name']}: address of the source",
                row["paper_url"],
                row["source_url"],
                "Measured: source_url of the importer config of the source.",
            )
    if reference.HUB_CARD_LICENSE.lower() != reference.AGGREGATE_LICENSE.lower():
        add(
            "Appendix D",
            "licence of the aggregate",
            reference.AGGREGATE_LICENSE,
            reference.HUB_CARD_LICENSE,
            f"Measured: the `license` field of the dataset card on the Hub. {AGGREGATE_LICENSE_NOTE}",
        )

    for rank, row in ranks.items():
        if row["paper_taxa"] is not None and row["taxa"] != row["paper_taxa"]:
            note = "Measured: distinct lineages of the plankton images down to the rank."
            if row["values"] != row["taxa"]:
                note += f" The {rank} column has {row['values']} distinct values."
            add("Section 2.2", f"taxa at {rank}", row["paper_taxa"], row["taxa"], note)
    for row in species_coverage(counts).iter_rows(named=True):
        if row["samples_at_species"]:
            shown = f"the colour of its cell stands for {row['paper_low']:.4f} to {row['paper_high']:.4f}"
            if row["paper_low"] > 0:
                shown = f"Figure 2 of the paper does not show zero there either: {shown}."
            else:
                shown = f"In Figure 2 of the paper, {shown}."
            add(
                "Section 2.2",
                f"{row['name']}: coverage at Species",
                "0",
                _coverage_text(row),
                f"Measured: of the plankton images of the source that have a lineage, the share that has a species "
                f"(equation 5). {shown}",
            )

    unranked = plankton_labels_without_lineage(counts)
    if unranked.height:
        labels = "; ".join(
            f"{row['dataset']} '{row['original_label']}' ({row['images']:,})" for row in unranked.iter_rows(named=True)
        )
        add(
            "Section 2.1",
            "labels without a lineage",
            "non-plankton samples only",
            f"{unranked.height} plankton labels, {int(unranked['images'].sum()):,} images",
            f"They are {labels}.",
        )

    renamed = renamed_without_lineage(counts)
    if renamed.height:
        rule = proposed_label_rule(counts)
        kept = rule.filter(pl.col("rule") == NO_LINEAGE_KEPT)
        other = rule.filter(pl.col("rule") == NO_LINEAGE_RENAMED)
        kept_labels, other_labels = int(kept["labels"].sum()), int(other["labels"].sum())
        largest = "; ".join(
            f"'{row['proposed_label']}' ({row['labels']} labels, {row['images']:,} images)"
            for row in renamed.head(4).iter_rows(named=True)
        )
        add(
            "Section 2.1",
            "proposed label of the labels without a lineage",
            "the original annotation",
            f"the original annotation for {kept_labels} of {kept_labels + other_labels} labels "
            f"({int(kept['images'].sum()):,} images); another label for {other_labels} ({int(other['images'].sum()):,} images)",
            f"Measured: the proposed label compared with the original label, character for character. The {other_labels} "
            f"labels were given {renamed.height} proposed labels; those with the most images are {largest}.",
        )

    published = None
    if metadata_dir is not None:
        published = schema(metadata_dir)
    available = {feature for feature, _ in TABLE_4}
    if published is not None:
        available = set(published.filter(pl.col("published_type").is_not_null())["feature"].to_list())
    missing = [name for name in reference.GEO_ENVIRONMENTAL_VARIABLES if TEXT_VARIABLE_COLUMNS.get(name) not in available]
    unnamed = [column for column in GEO_ENVIRONMENTAL_COLUMNS if column not in TEXT_VARIABLE_COLUMNS.values()]
    if missing:
        where = "Table 4 and the published dataset have" if published is not None else "Table 4 has"
        note = f"{where} no column for {', '.join(missing)}; the sixth variable there is {', '.join(unnamed)}."
        if published is not None and "Humidity" not in available:
            note = (
                f"Table 4 and this copy have no column for {', '.join(missing)}; the sixth variable of Table 4 is "
                "Humidity, which is in Table 4 only: the build keeps it as custom_metadata.instrument_humidity."
            )
        add("Section 2.1 (text), Table 4", "geo-environmental variables", ", ".join(missing), ", ".join(unnamed), note)

    # A build's copy names the column water_temperature and holds what Table 4 describes.
    held = "Temperature"
    if metadata_dir is not None:
        held = temperature_column(scan_metadata(metadata_dir).collect_schema().names()) or held
    note = IFCB_READINGS_NOTE
    if metadata_dir is not None and held == "Temperature":
        values = temperature_values(metadata_dir)
        if values["images"]:
            note += (
                f" Its {values['images']:,} finite values ({', '.join(values['sources'])}) run from "
                f"{values['min']:.1f} to {values['max']:.1f}."
            )
    if held == "Temperature":
        add(
            "Table 4",
            "what Temperature holds",
            reference.TABLE_4_TEMPERATURE,
            "the temperature the IFCB instrument records for each sample bin",
            note,
        )

    for column, examples in reference.TABLE_4_EXAMPLES.items():
        if column not in counts.columns:
            continue
        values = sorted(counts[column].drop_nulls().unique().to_list())
        absent = [example for example in examples if example not in values]
        if absent:
            held = ", ".join(values) if len(values) <= 20 else f"{len(values)} values, none of them these"
            add(
                "Table 4",
                f"example values of {column}",
                ", ".join(absent),
                held,
                f"Measured: the values the {column} column holds.",
            )

    if published is not None:
        unlisted = published.filter(pl.col("paper_type").is_null())["feature"].to_list()
        absent = published.filter(pl.col("published_type").is_null())["feature"].to_list()
        if unlisted or absent:
            parts = []
            if unlisted:
                parts.append(f"Not in Table 4: {', '.join(unlisted)}.")
            if absent:
                parts.append(f"Not in the published dataset: {', '.join(absent)}.")
            listed, held = str(len(TABLE_4)), str(published.filter(pl.col("published_type").is_not_null()).height)
            if listed == held:  # as many features on each side, but not the same ones: the names are the difference
                listed, held = f"{listed} (with {', '.join(absent)})", f"{held} (with {', '.join(unlisted)})"
            add("Table 4", "features", listed, held, " ".join(parts))
        for row in published.filter(~pl.col("matches")).iter_rows(named=True):  # a null (nothing to compare) is not kept
            add("Table 4", f"type of {row['feature']}", row["paper_type"], row["published_type"])

    schema_ = {name: pl.String for name in ("element", "quantity", "paper", "measured", "note")}
    return pl.DataFrame(rows, schema=schema_)


def _markdown(frame: pl.DataFrame, float_format: str = "{:.3f}") -> str:
    """A small GitHub-flavoured table of ``frame``."""

    def cell(value) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, float):
            return float_format.format(value)
        if isinstance(value, int):
            return f"{value:,}"
        return str(value).replace("|", "\\|")

    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "|".join(" --- " for _ in frame.columns) + "|"]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in frame.iter_rows()]
    return "\n".join(lines)


def _headline_table(numbers: dict[str, object]) -> pl.DataFrame:
    """The measured headline counts beside the paper's, as text."""
    paper = reference.HEADLINE
    return pl.DataFrame(
        [
            {"quantity": "images", "measured": f"{numbers['images']:,}", "paper": paper["images"]},
            {
                "quantity": "source datasets",
                "measured": str(numbers["source_datasets"]),
                "paper": str(paper["source_datasets"]),
            },
            {
                "quantity": "imaging systems (distinct instruments of Table 1)",
                "measured": str(numbers["imaging_systems"]),
                "paper": str(paper["imaging_systems"]),
            },
            {
                "quantity": "imaging systems (distinct labels of the dataset card on the Hub)",
                "measured": str(numbers["imaging_systems_hub_card"]),
                "paper": str(paper["imaging_systems"]),
            },
            {"quantity": "plankton images", "measured": f"{numbers['plankton_images']:,}", "paper": paper["plankton_images"]},
            {
                "quantity": "plankton images that have a lineage",
                "measured": f"{numbers['plankton_images_with_lineage']:,}",
                "paper": "",
            },
            {
                "quantity": "plankton classes (distinct lineages)",
                "measured": str(numbers["plankton_classes"]),
                "paper": f"{paper['plankton_classes']} (abstract), "
                f"{paper['plankton_classes_in_contributions']} (contributions)",
            },
            {
                "quantity": "distinct proposed labels of the plankton images",
                "measured": str(numbers["plankton_proposed_labels"]),
                "paper": "",
            },
            {
                "quantity": "plankton images without any rank",
                "measured": f"{numbers['plankton_images_without_lineage']:,} under "
                f"{numbers['plankton_labels_without_lineage']} labels",
                "paper": "",
            },
            {
                "quantity": "classes identified at species level",
                "measured": str(numbers["species_level_classes"]),
                "paper": str(paper["species_level_classes"]),
            },
            {
                "quantity": "plankton images labelled to species",
                "measured": f"{numbers['species_level_share']:.2%}",
                "paper": paper["species_level_share"],
            },
            {
                "quantity": "plankton images labelled to genus, not further",
                "measured": f"{numbers['genus_level_share']:.2%}",
                "paper": paper["genus_level_share"],
            },
            {
                "quantity": "plankton images that have a genus, those labelled to species included",
                "measured": f"{numbers['genus_reached_share']:.2%}",
                "paper": paper["genus_level_share"],
            },
            {"quantity": "non-plankton images", "measured": f"{numbers['non_plankton_images']:,}", "paper": ""},
        ]
    )


def write_report(counts: pl.DataFrame, out_dir: str | os.PathLike, *, metadata_dir: str | os.PathLike | None = None) -> Path:
    """Write every statistic as CSV and one Markdown summary laying the paper's numbers beside them.

    Files: ``table1_sources.csv`` (every column of :func:`source_table`), ``headline.csv``,
    ``root_classes.csv``, ``taxa_per_rank.csv``, ``proposed_label_rule.csv``,
    ``differences.csv`` (:func:`differences`) and ``dataset_statistics.md``, whose last
    section is that list of differences; with ``metadata_dir``, ``metadata_coverage.csv`` and
    ``table4_schema.csv`` too.

    Args:
        counts: The table of :func:`planktonzilla.paper.metadata.class_counts`.
        out_dir: Where to write.
        metadata_dir: The metadata copy ``counts`` came from. When given, the per-source
            availability of the geo-environmental variables and the schema are reported too.

    Returns:
        The path of ``dataset_statistics.md``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = source_table(counts)
    ranks = taxa_per_rank(counts)
    rule = proposed_label_rule(counts)
    numbers = headline(counts)
    composition = root_classes(counts)
    unranked = plankton_labels_without_lineage(counts)
    gaps = differences(counts, metadata_dir=metadata_dir)
    measured_vs_paper = _headline_table(numbers)

    sources.write_csv(out_dir / "table1_sources.csv")
    measured_vs_paper.write_csv(out_dir / "headline.csv")
    composition.write_csv(out_dir / "root_classes.csv", float_precision=6)
    ranks.write_csv(out_dir / "taxa_per_rank.csv", float_precision=6)
    rule.write_csv(out_dir / "proposed_label_rule.csv")
    gaps.write_csv(out_dir / "differences.csv")

    present = [SOURCE_BY_KEY[key] for key in sources["dataset"].to_list() if key in SOURCE_BY_KEY]
    by_instrument: dict[str, int] = {}
    for source in present:
        by_instrument[source.instrument] = by_instrument.get(source.instrument, 0) + 1
    shared = ", ".join(f"{name} for {count}" for name, count in by_instrument.items() if count > 1) or "none shared"
    known = sources.filter(pl.col("license_match").is_not_null())
    differing = known.filter(~pl.col("license_match"))["name"].to_list()
    # The five sources of the sentence on the species coverage, those that agree with it included; no line
    # when the table has none of them.
    covered = [f"{row['name']} {_coverage_text(row)}" for row in species_coverage(counts).iter_rows(named=True)]
    zero_coverage = [
        "Taxonomic coverage at Species (equation 5: of the plankton images of a source that have a lineage, the share "
        "that has a species) of the sources for which section 2.2 says it is zero: " + "; ".join(covered) + ".",
        "",
    ]
    if not covered:
        zero_coverage = []

    parts = ["# Planktonzilla-17M: dataset statistics", ""]
    if metadata_dir is not None:
        parts += [f"Computed from {read_info(metadata_dir).describe()}.", ""]
    parts += [
        "## Section 2.1: headline counts",
        "",
        _markdown(measured_vs_paper),
        "",
        f"Imaging systems: Table 1 gives the {len(present)} sources {numbers['imaging_systems']} distinct instruments "
        f"({shared}); the text of the paper says {reference.HEADLINE['imaging_systems']}. The dataset card on the Hub "
        f"names {numbers['imaging_systems_hub_card']} distinct imaging systems for the same sources.",
        "",
        "## Section 2.1: what the images are",
        "",
        "`living` holds plankton and the organisms that are not plankton.",
        "",
        _markdown(composition),
        "",
        "## Table 1: constituent datasets",
        "",
        "`classes` are the distinct original labels of a source over all its images. `plankton_classes` are the",
        "distinct lineages of its plankton images; a plankton image without any rank is in no class and is counted in",
        "`plankton_samples_without_lineage`.",
        "",
        _markdown(
            sources.select(
                "dataset",
                "name",
                "instrument",
                "samples",
                "samples_printed",
                "paper_samples",
                "classes",
                "paper_classes",
                "plankton_samples",
                "plankton_classes",
                "plankton_samples_without_lineage",
            )
        ),
        "",
        f"Sum of `samples`: {int(sources['samples'].sum()):,}. Sum of the paper's printed column: "
        f"{numbers['printed_samples_sum']:,} ({humanize(numbers['printed_samples_sum'])}).",
        "",
        "## Table 8: licences and origins",
        "",
        "`license` is what the repository records for the source (`DATASET_LICENSES`, its importer config);",
        "`paper_license` is what Table 8 prints. Neither is measured: the published data has no licence column. The",
        "dataset repository on the Hub states a licence per source twice (as read at revision 7fd542ef): its LICENSE.md",
        "agrees with `DATASET_LICENSES` for the fifteen sources of the paper, and the table of its card still shows the",
        "values of Table 8. `paper_url` is the link of Table 8; `source_url` the address in the importer config.",
        "",
        _markdown(
            sources.select("dataset", "name", "license", "paper_license", "license_match", "host", "paper_url", "source_url")
        ),
        "",
        f"{len(differing)} of {known.height} licences differ" + (f": {', '.join(differing)}." if differing else "."),
        "",
        f"The aggregate: Appendix D releases it under {reference.AGGREGATE_LICENSE}; the `license` field of its dataset "
        f"card on the Hub is `{reference.HUB_CARD_LICENSE}`. {AGGREGATE_LICENSE_NOTE}",
        "",
        "## Section 2.2: taxa per rank (plankton images)",
        "",
        "`taxa` are distinct lineages down to the rank, `values` distinct values of the rank's column. `share` is the",
        "share of the plankton images that have the rank, `deepest_share` of those whose label stops there.",
        "",
        _markdown(ranks, float_format="{:.4f}"),
        "",
        *zero_coverage,
        "## Section 2.1: the proposed label",
        "",
        _markdown(rule),
        "",
        f"`{NO_LINEAGE_KEPT}`: a label without any rank whose proposed label is its original annotation, which is",
        f"what the rule says of all of them. `{NO_LINEAGE_RENAMED}`: one whose proposed label is something else.",
        "",
    ]
    if unranked.height:
        parts += ["The plankton labels without any rank:", "", _markdown(unranked), ""]
    renamed = renamed_without_lineage(counts)
    if renamed.height:
        parts += [
            "The proposed labels given to labels without any rank in place of their annotation:",
            "",
            _markdown(renamed),
            "",
        ]
    if metadata_dir is not None:
        coverage = metadata_coverage(metadata_dir)
        columns = schema(metadata_dir)
        coverage.write_csv(out_dir / "metadata_coverage.csv", float_precision=6)
        columns.write_csv(out_dir / "table4_schema.csv")
        parts += [
            "## Section 2.1: availability of the geo-environmental variables",
            "",
            "Share of the images of each source that carry the variable (a finite number, a non-empty string).",
            "",
            _markdown(coverage),
            "",
            "## Table 4: features",
            "",
            _markdown(columns),
            "",
        ]
    parts += [
        "## Differences from the paper",
        "",
        "Every comparison above in which the paper's value and the measured one disagree. For a licence or an address,",
        "`measured` is what is declared: by the repository for a source, by the dataset card on the Hub for the aggregate.",
        "",
        _markdown(gaps) if gaps.height else "None.",
        "",
    ]

    path = out_dir / "dataset_statistics.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
