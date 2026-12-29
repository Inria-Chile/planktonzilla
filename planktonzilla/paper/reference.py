"""
(c) Inria

The numbers the paper reports (arXiv:2606.00080v1 of 22 May 2026), transcribed from its text and
tables so that a reproduction can be laid beside them.

Nothing is computed from these values. Each command of ``pz_paper`` computes its numbers from the
data and uses this module only to print the paper's value next to its own, with the difference.

Three things in the paper itself are worth knowing before reading a comparison:

- Table 1 and Table 8 give FlowCAMNet 141K images and 38 classes. The sample counts of Table 1
  then sum to 17.24M, not to the 17.4M of the text; the published dataset holds 301,247
  FlowCAMNet images under 93 labels, with which the fifteen sources do sum to 17,404,047.
- The abstract and section 2.1 count 602 plankton classes; the list of contributions, 604.
- Table 7 (the full hold-out set, 821,211 samples) prints the same 126 numbers as Table 3 (the
  220 unseen classes, 113,089 samples). They are two different evaluations, so one of the two
  tables does not hold the numbers of its caption; :data:`TABLE_7` therefore points at
  :data:`TABLE_3` instead of repeating it.
"""

from planktonzilla.paper.constants import RANKS

# ── Section 2.1, Table 1 and Table 8 ─────────────────────────────────────────────────────────
# dataset key -> (samples as printed, classes, licence as printed in Table 8)
TABLE_1: dict[str, tuple[str, int, str]] = {
    "global_uvp5": ("7.41M", 254, "CC-BY-NC-4.0"),
    "whoi": ("3.56M", 103, "MIT"),
    "jedioceans": ("1.92M", 95, "CC-BY-SA-4.0"),
    "zooscan": ("1.45M", 120, "CC-BY-NC-4.0"),
    "zoocamnet": ("1.29M", 93, "CC-BY-NC-4.0"),
    "uvp6net": ("634K", 54, "CC-BY-NC-4.0"),
    "isiisnet": ("408K", 32, "CC-BY-NC-4.0"),
    "planktoscope": ("180K", 263, "CC-BY-NC-4.0"),
    "flowcamnet": ("141K", 38, "CC-BY-NC-4.0"),
    "medplanktonset": ("77.3K", 139, "CC-BY-NC-4.0"),
    "syke_ifcb_2022": ("63.1K", 50, "CC-BY-NC-4.0"),
    "planktonset1.0": ("60.7K", 121, "CC-BY-NC-4.0"),
    "sykezooscan2024": ("22.8K", 20, "CC-BY-NC-4.0"),
    "zoolake": ("17.9K", 35, "CC-BY-4.0"),
    "lensless": ("6.4K", 10, "CC-BY-4.0"),
}

# Table 8, column "Source": the address behind the link of each row. They are the fifteen link
# annotations of page 18 of the PDF, which come in the order of the rows.
TABLE_8_URLS: dict[str, str] = {
    "global_uvp5": "https://www.seanoe.org/data/00964/107583/",
    "whoi": "https://github.com/hsosik/WHOI-Plankton",
    "jedioceans": "https://dbarchive.biosciencedbc.jp/data/jedisystem-oceansdb/LATEST/README_e.html#Sec3",
    "zooscan": "https://www.seanoe.org/data/00446/55741/",
    "zoocamnet": "https://www.seanoe.org/data/00907/101928/",
    "uvp6net": "https://www.seanoe.org/data/00908/101948/",
    "isiisnet": "https://www.seanoe.org/data/00908/101950/",
    "planktoscope": "https://www.seanoe.org/data/00989/110078/",
    "flowcamnet": "https://www.seanoe.org/data/00908/101961/",
    "medplanktonset": "https://zenodo.org/records/15471023",
    "syke_ifcb_2022": "https://b2share.eudat.eu/records/abf913e5a6ad47e6baa273ae0ed6617a",
    "planktonset1.0": "https://www.ncei.noaa.gov/archive/archive-management-system/OAS/bin/prd/jquery/accession/download/127422",
    "sykezooscan2024": "https://etsin.fairdata.fi/dataset/6fa42787-9772-41a5-a6fc-0dde489ed908",
    "zoolake": "https://opendata.eawag.ch/dataset/52b6ba86-5ecb-448c-8c01-eec7cb209dc7",
    "lensless": "https://ibm.ent.box.com/v/PlanktonData",
}

# Appendix D: "Our aggregated dataset is released under the CC-BY-NC-4.0 license."
AGGREGATE_LICENSE = "CC-BY-NC-4.0"

# Section 2.1: "Geo-environmental variables (longitude, latitude, minimum depth, maximum depth,
# temperature, and salinity) were collected when publicly accessible". Table 4 has a column for
# each of the first five; its sixth is "Humidity ... Humidity of the sample", and it has none
# for salinity.
GEO_ENVIRONMENTAL_VARIABLES: tuple[str, ...] = (
    "longitude",
    "latitude",
    "minimum depth",
    "maximum depth",
    "temperature",
    "salinity",
)

# Table 4, the description of the column Temperature. The published column holds something
# else: the temperature the IFCB records in the header of each sample bin, for WHOI alone. A
# build names its column water_temperature and fills it with water temperature (KI-42).
TABLE_4_TEMPERATURE = "Water temperature at sampling location"

# Table 4, the values its descriptions give as examples: "Source dataset identifier (e.g.,
# flowcamnet, isiisnet, whoi-plankton)", "High-level category (e.g., living, detritus, inert,
# artifact)", "Additional qualifier (e.g., full_body, part, larvae, egg)".
TABLE_4_EXAMPLES: dict[str, tuple[str, ...]] = {
    "dataset": ("flowcamnet", "isiisnet", "whoi-plankton"),
    "root_class": ("living", "detritus", "inert", "artifact"),
    "qualifier": ("full_body", "part", "larvae", "egg"),
}

# Not from the paper: the column "Imaging System" of the dataset card on the Hub
# (project-oceania/planktonzilla-17M, README.md at revision 7fd542ef). It is kept here because it
# is the one published place where the fifteen sources have thirteen distinct imaging systems,
# the number of the abstract; the instruments of Table 1 are twelve.
HUB_CARD_IMAGING_SYSTEMS: dict[str, str] = {
    "global_uvp5": "UVP5",
    "whoi": "Microscopy",
    "jedioceans": "Observatory System",
    "zooscan": "ZooScan",
    "zoocamnet": "ZooCAM",
    "uvp6net": "UVP6",
    "isiisnet": "ISIIS",
    "planktoscope": "PlanktoScope",
    "flowcamnet": "FlowCAM",
    "medplanktonset": "IFCB",
    "syke_ifcb_2022": "IFCB",
    "planktonset1.0": "ISIIS-2",
    "sykezooscan2024": "ZooScan",
    "zoolake": "Dual Scripps Camera",
    "lensless": "Lensless Microscope",
}

# Not from the paper either: the licence the same card declares for the dataset as a whole, the
# ``license`` field of its front matter at the same revision. It names none: the card's section
# "Licensing" and the LICENSE.md beside it give the aggregate no single licence. Every image
# keeps the licence of its source, the project's own contributions (the harmonised taxonomy,
# derived metadata, splits, documentation) are under CC BY 4.0 and, by LICENSE.md, the
# compilation is under CC0 1.0. It is kept here to be laid beside AGGREGATE_LICENSE.
HUB_CARD_LICENSE = "other"

# "17.4 million images", "15 individual source datasets", "thirteen imaging systems",
# "3.74M correspond to plankton observations, covering 602 distinct classes, of which 201 are
# identified at the species level".
HEADLINE: dict[str, object] = {
    "images": "17.4M",
    "source_datasets": 15,
    "imaging_systems": 13,
    "plankton_images": "3.74M",
    "plankton_classes": 602,
    "plankton_classes_in_contributions": 604,
    "species_level_classes": 201,
    "species_level_share": "about 6%",
    "genus_level_share": "approximately 30%",
}

# Section 2.2: "5 kingdoms, 29 phyla, 62 classes, 155 orders, 242 families, 289 genera, and 201
# unique species".
TAXA_PER_RANK: dict[str, int] = dict(zip(RANKS, (5, 29, 62, 155, 242, 289, 201), strict=True))

# Section 2.2: "ISIISNet, Jedi System/Oceans_CPICS, SYKE ZooScan2024, PlanktonSet 1.0 and
# ZooCAMNet exhibit little to no species-level diversity. This is further confirmed by their
# taxonomic coverage, which is zero at the species rank." The five sources, in that order. The
# coverage panel of the paper's own Figure 2 (FIGURE_2_BINS below) is at its lowest entry for
# three of them only: the cells of JEDI and ZooCAMNet at Species are entries 5 and 1.
ZERO_SPECIES_COVERAGE: tuple[str, ...] = ("isiisnet", "jedioceans", "sykezooscan2024", "planktonset1.0", "zoocamnet")

# Section 3.1 and Appendix C.
EXPERIMENT: dict[str, int] = {
    "unseen_classes": 220,
    "unseen_samples": 113_089,
    "holdout_samples": 821_211,
}

# ── Figure 2 ─────────────────────────────────────────────────────────────────────────────────
# Figure 2, read from the PDF. Each of its four panels is a lossless raster in which a cell has
# the colour of an entry (0 to 255) of matplotlib's viridis table, so a cell stands for an
# interval of 1/256 of its colour bar. That is so for 414 of the 420 cells; the six others
# have a colour that two entries share (FIGURE_2_SHARED_ENTRIES below), are recorded as the
# lower of the two and stand for 2/256. Rows: the fifteen sources in the order of the figure
# (the order of planktonzilla.paper.constants.SOURCES); columns: Kingdom to Species.
FIGURE_2_BINS: dict[str, tuple[tuple[int, ...], ...]] = {
    "shannon_diversity": (
        (80, 121, 126, 106, 92, 62, 96),  # global_uvp5
        (4, 56, 52, 166, 165, 187, 77),  # whoi
        (47, 71, 76, 77, 52, 50, 0),  # jedioceans
        (19, 99, 127, 145, 228, 178, 136),  # zooscan
        (45, 91, 106, 140, 177, 130, 0),  # zoocamnet
        (67, 100, 110, 98, 68, 31, 51),  # uvp6net
        (38, 104, 115, 126, 92, 47, 0),  # isiisnet
        (47, 127, 128, 210, 232, 255, 234),  # planktoscope
        (65, 101, 83, 193, 210, 228, 137),  # flowcamnet
        (8, 66, 65, 205, 207, 220, 231),  # medplanktonset
        (72, 114, 118, 172, 181, 183, 152),  # syke_ifcb_2022
        (62, 167, 180, 177, 145, 131, 0),  # planktonset1.0
        (0, 45, 89, 86, 86, 96, 0),  # sykezooscan2024
        (69, 126, 142, 167, 182, 192, 38),  # zoolake
        (47, 69, 136, 136, 170, 170, 154),  # lensless
    ),
    "shannon_evenness": (
        (252, 150, 131, 93, 79, 56, 137),  # global_uvp5
        (11, 83, 65, 150, 145, 158, 89),  # whoi
        (149, 93, 93, 121, 112, 126, 0),  # jedioceans
        (97, 137, 149, 145, 203, 193, 189),  # zooscan
        (113, 123, 135, 154, 179, 153, 0),  # zoocamnet
        (211, 137, 149, 125, 98, 56, 254),  # uvp6net
        (189, 155, 166, 210, 229, 238, 0),  # isiisnet
        (117, 149, 134, 184, 182, 190, 196),  # planktoscope
        (206, 167, 137, 206, 205, 217, 207),  # flowcamnet
        (21, 91, 81, 193, 176, 177, 180),  # medplanktonset
        (179, 190, 164, 178, 186, 181, 175),  # syke_ifcb_2022
        (197, 225, 211, 192, 180, 183, 0),  # planktonset1.0
        (0, 112, 147, 143, 166, 159, 0),  # sykezooscan2024
        (218, 209, 213, 213, 213, 212, 190),  # zoolake
        (148, 173, 241, 241, 255, 255, 255),  # lensless
    ),
    "novelty": (
        (0, 28, 67, 75, 90, 82, 34),  # global_uvp5
        (0, 28, 26, 64, 52, 55, 69),  # whoi
        (0, 0, 40, 10, 6, 2, 4),  # jedioceans
        (0, 0, 13, 21, 38, 17, 30),  # zooscan
        (0, 28, 0, 16, 17, 14, 4),  # zoocamnet
        (0, 0, 0, 0, 0, 0, 0),  # uvp6net
        (0, 0, 0, 0, 0, 0, 0),  # isiisnet
        (0, 57, 26, 59, 79, 120, 156),  # planktoscope
        (0, 0, 0, 5, 6, 14, 13),  # flowcamnet
        (0, 0, 26, 37, 55, 76, 255),  # medplanktonset
        (0, 0, 26, 48, 38, 55, 82),  # syke_ifcb_2022
        (0, 0, 13, 16, 13, 11, 0),  # planktonset1.0
        (0, 0, 0, 5, 3, 5, 0),  # sykezooscan2024
        (0, 0, 13, 16, 27, 44, 8),  # zoolake
        (0, 0, 26, 26, 24, 23, 34),  # lensless
    ),
    "coverage": (
        (255, 238, 229, 132, 125, 107, 0),  # global_uvp5
        (255, 255, 248, 221, 216, 216, 27),  # whoi
        (255, 252, 192, 7, 6, 6, 5),  # jedioceans
        (255, 255, 235, 208, 151, 33, 17),  # zooscan
        (255, 247, 240, 219, 99, 71, 1),  # zoocamnet
        (255, 241, 236, 162, 80, 70, 1),  # uvp6net
        (255, 247, 239, 69, 26, 16, 0),  # isiisnet
        (255, 255, 250, 205, 183, 162, 44),  # planktoscope
        (255, 252, 130, 114, 98, 57, 17),  # flowcamnet
        (255, 255, 252, 244, 230, 219, 99),  # medplanktonset
        (255, 255, 253, 247, 219, 219, 58),  # syke_ifcb_2022
        (255, 238, 201, 140, 90, 85, 0),  # planktonset1.0
        (255, 255, 255, 236, 125, 125, 0),  # sykezooscan2024
        (255, 255, 244, 223, 223, 223, 8),  # zoolake
        (255, 255, 255, 255, 255, 255, 204),  # lensless
    ),
}

# The entries of the viridis table that are one colour in a raster, lower entry -> upper entry.
# A raster holds the table in 8 bits per channel, which matplotlib gets by cutting off the
# fraction: 104 and 105 both come out as (40, 122, 142), 137 and 138 as (30, 153, 138), and
# the 252 other entries have a colour of their own. A cell of one of these two colours is
# either entry. They are written down here, and not asked of matplotlib, because scoring a
# table against the figure must not need a development dependency.
FIGURE_2_SHARED_ENTRIES: dict[int, int] = {104: 105, 137: 138}

# Upper end of each colour bar of Figure 2 (the lower end is 0). Those of the Shannon and of
# the novelty panel are the panel's largest value, recovered from the positions of the bar's
# tick marks: 3.449 is PlanktoScope at Genus, 0.3073 is 59 of 192, MedPlanktonSet at Species.
FIGURE_2_UPPER: dict[str, float] = {
    "shannon_diversity": 3.44889,
    "shannon_evenness": 1.0,
    "novelty": 59 / 192,
    "coverage": 1.0,
}

# ── Tables 2, 3 and 7: Macro-F1 per rank, Kingdom to Species ─────────────────────────────────
# setting -> model key (planktonzilla.paper.constants.MODELS) -> seven values.
Scores = dict[str, dict[str, tuple[float, ...]]]

TABLE_2: Scores = {
    "zero_shot": {
        "bioclip": (0.184, 0.042, 0.022, 0.010, 0.007, 0.005, 0.004),
        "bioclip2": (0.287, 0.086, 0.046, 0.034, 0.020, 0.016, 0.013),
    },
    "one_shot": {
        "bioclip": (0.411, 0.244, 0.198, 0.170, 0.141, 0.134, 0.128),
        "bioclip2": (0.457, 0.284, 0.229, 0.193, 0.160, 0.148, 0.137),
    },
    "five_shot": {
        "bioclip": (0.496, 0.361, 0.298, 0.270, 0.235, 0.224, 0.215),
        "bioclip2": (0.527, 0.399, 0.333, 0.296, 0.254, 0.239, 0.224),
    },
    "standard": {
        "pz-vit-b-16-bioclip": (0.932, 0.858, 0.810, 0.800, 0.768, 0.752, 0.734),
        "pz-vit-b-16-openai": (0.961, 0.905, 0.865, 0.853, 0.822, 0.797, 0.786),
        "supervised-vit-b-16": (0.979, 0.954, 0.911, 0.905, 0.882, 0.878, 0.867),
        "pz-vit-l-14-bioclip2": (0.964, 0.888, 0.856, 0.852, 0.833, 0.823, 0.816),
        "pz-vit-l-14-laion2b": (0.967, 0.927, 0.878, 0.873, 0.845, 0.839, 0.825),
        "supervised-vit-l-14": (0.980, 0.958, 0.911, 0.906, 0.889, 0.882, 0.874),
    },
}

TABLE_3: Scores = {
    "zero_shot": {
        "bioclip": (0.346, 0.102, 0.032, 0.018, 0.013, 0.011, 0.010),
        "pz-vit-b-16-bioclip": (0.282, 0.100, 0.057, 0.039, 0.030, 0.026, 0.023),
        "pz-vit-b-16-openai": (0.408, 0.204, 0.118, 0.088, 0.072, 0.065, 0.055),
        "bioclip2": (0.292, 0.114, 0.052, 0.036, 0.026, 0.019, 0.015),
        "pz-vit-l-14-laion2b": (0.428, 0.238, 0.132, 0.098, 0.089, 0.079, 0.068),
        "pz-vit-l-14-bioclip2": (0.391, 0.206, 0.123, 0.100, 0.089, 0.080, 0.070),
    },
    "one_shot": {
        "bioclip": (0.444, 0.227, 0.162, 0.133, 0.121, 0.113, 0.102),
        "pz-vit-b-16-bioclip": (0.510, 0.246, 0.171, 0.137, 0.121, 0.111, 0.101),
        "pz-vit-b-16-openai": (0.549, 0.296, 0.204, 0.166, 0.150, 0.139, 0.128),
        "bioclip2": (0.509, 0.274, 0.188, 0.153, 0.140, 0.127, 0.117),
        "pz-vit-l-14-laion2b": (0.536, 0.293, 0.196, 0.165, 0.151, 0.140, 0.127),
        "pz-vit-l-14-bioclip2": (0.535, 0.319, 0.220, 0.177, 0.164, 0.156, 0.142),
    },
    "five_shot": {
        "bioclip": (0.552, 0.326, 0.252, 0.226, 0.209, 0.194, 0.180),
        "pz-vit-b-16-bioclip": (0.607, 0.328, 0.246, 0.218, 0.199, 0.187, 0.172),
        "pz-vit-b-16-openai": (0.673, 0.398, 0.291, 0.259, 0.241, 0.228, 0.213),
        "bioclip2": (0.629, 0.374, 0.290, 0.252, 0.235, 0.217, 0.202),
        "pz-vit-l-14-laion2b": (0.664, 0.384, 0.278, 0.257, 0.242, 0.230, 0.214),
        "pz-vit-l-14-bioclip2": (0.646, 0.411, 0.295, 0.269, 0.256, 0.244, 0.226),
    },
}

# See the module docstring: the paper prints Table 3's numbers a second time under this caption.
TABLE_7: Scores = TABLE_3

TABLES: dict[str, Scores] = {"table2": TABLE_2, "table3": TABLE_3, "table7": TABLE_7}

# ── Tables 5 and 6: training hyperparameters ─────────────────────────────────────────────────
TABLE_5_CLIP: dict[str, object] = {
    "input_size": 224,
    "batch_size": 16_384,
    "learning_rate": 1e-4,
    "warmup_steps": 1_000,
    "scheduler": "cosine",
    "max_epochs": 100,
    "weight_decay": 0.2,
}
TABLE_6_SUPERVISED: dict[str, object] = {
    "input_size": 224,
    "batch_size": 64,
    "learning_rate": 1e-4,
    "warmup_steps": 1_000,
    "scheduler": "cosine",
    "max_epochs": 20,
    "weight_decay": 0.2,
}
