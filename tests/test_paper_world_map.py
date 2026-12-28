"""
(c) Inria

Tests of planktonzilla.paper.world_map: the sampling positions of the composite and Figure 1.

The positions are checked on a few rows worked out by hand: what a position is (finite, on the
globe), what rounding merges, what the frame of the map is. The figure is checked for what was
measured on the paper's: the colour of each source, the order of the legend, markers of one
size under the coastlines and borders, the frame at the box of the points.

No test needs a Natural Earth file or the network. The base map is drawn from three shapefiles
of one rectangle each, written by the test in the layout cartopy expects, with cartopy's own
data directory emptied, its cache of shapes cleared and its download function replaced by one
that records the attempt and fails, which is also how the behaviour without a network is tested.
"""

from __future__ import annotations

import inspect
import io
import json
import logging
import math
import re
import sys
import urllib.error
import urllib.parse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import polars as pl
import pytest
from matplotlib.collections import PathCollection
from PIL import Image

from planktonzilla.paper import metadata, world_map

# The colours measured on the paper's figure, and the names of its legend in its order.
PAPER_COLORS = {
    "flowcamnet": "#8dd3c7",
    "global_uvp5": "#bc80bd",
    "jedioceans": "#bebada",
    "uvp6net": "#80b1d3",
    "whoi": "#ccebc5",
    "zooscan": "#b3de69",
}
PAPER_LEGEND = ["FlowCAMNet", "GlobalUVP5Net", "JediOceans CPICS", "UVP6Net", "WHOI-plankton", "ZooScanNet"]


def positions(rows) -> pl.DataFrame:
    """A table in the shape of ``sample_locations`` from ``(dataset, latitude, longitude, samples)``."""
    schema = {"dataset": pl.String, "latitude": pl.Float64, "longitude": pl.Float64, "samples": pl.UInt32}
    return pl.DataFrame([dict(zip(schema, row, strict=True)) for row in rows], schema=schema)


# Seven positions of the six sources the paper draws; their box is 320 degrees by 124.
LOCATIONS = positions(
    [
        ("zooscan", 43.7, 7.3, 10),
        ("zooscan", 43.6, 7.4, 5),
        ("whoi", 41.3, -70.6, 100),
        ("flowcamnet", -20.0, 100.0, 3),
        ("global_uvp5", 60.0, -150.0, 8),
        ("jedioceans", 35.0, 139.0, 1),
        ("uvp6net", -64.0, 170.0, 2),
    ]
)
BOX = (-150.0, 170.0, -64.0, 60.0)


def scatters(axis) -> list[PathCollection]:
    """The marker layers of a map, in the order they were drawn (a base map's layers are collections too)."""
    return [collection for collection in axis.collections if isinstance(collection, PathCollection)]


# ----------------------------------------------------------------------------------------
# The positions
# ----------------------------------------------------------------------------------------

NAN, INF = float("nan"), float("inf")

# (dataset, Latitude, Longitude), one row per image.
IMAGES = (
    ("whoi", 41.3251, -70.5667),
    ("whoi", 41.3251, -70.5667),
    ("whoi", 41.3251, -70.5667),
    ("zooscan", 43.681, 7.312),  # two casts a few hundred metres apart
    ("zooscan", 43.684, 7.314),
    ("zooscan", 43.69, 7.31),
    ("planktoscope", NAN, NAN),  # a missing coordinate stored as NaN
    ("uvp6net", None, 10.0),  # and one stored as null
    ("uvp6net", 95.0, 10.0),  # not on the globe
    ("uvp6net", 10.0, 181.0),
    ("uvp6net", INF, 0.0),
    ("uvp6net", -90.0, 180.0),  # the pole and the date line are
)


def images(rows=IMAGES) -> pl.LazyFrame:
    schema = {"dataset": pl.String, "Latitude": pl.Float32, "Longitude": pl.Float32}
    return pl.DataFrame([dict(zip(schema, row, strict=True)) for row in rows], schema=schema).lazy()


def test_a_position_is_a_finite_point_of_the_globe_and_rounding_merges_neighbours():
    table = world_map.sample_locations(images())
    assert table.columns == ["dataset", "latitude", "longitude", "samples"]
    assert table["dataset"].to_list() == ["uvp6net", "whoi", "zooscan", "zooscan"]
    assert table["latitude"].to_list() == pytest.approx([-90.0, 41.33, 43.68, 43.69], abs=1e-5)
    assert table["longitude"].to_list() == pytest.approx([180.0, -70.57, 7.31, 7.31], abs=1e-5)
    # Twelve images, five of them without a position; the two casts are one point at two decimals.
    assert table["samples"].to_list() == [1, 3, 2, 1]


def test_the_positions_as_they_are_stored():
    table = world_map.sample_locations(images(), decimals=None)
    assert table["dataset"].to_list() == ["uvp6net", "whoi", "zooscan", "zooscan", "zooscan"]
    assert table["latitude"].to_list() == pytest.approx([-90.0, 41.3251, 43.681, 43.684, 43.69], abs=1e-5)
    assert table["samples"].to_list() == [1, 3, 1, 1, 1]
    assert int(table["samples"].sum()) == int(world_map.sample_locations(images())["samples"].sum()) == 7


def test_coarser_rounding_merges_more():
    table = world_map.sample_locations(images(), decimals=0)
    assert table.rows() == [("uvp6net", -90.0, 180.0, 1), ("whoi", 41.0, -71.0, 3), ("zooscan", 44.0, 7.0, 3)]
    assert world_map.sample_locations(images(), decimals=3).height == 5


def test_a_dataset_without_a_position_gives_an_empty_table():
    table = world_map.sample_locations(images([("planktoscope", NAN, NAN), ("isiisnet", None, None)]))
    assert table.height == 0 and table.columns == ["dataset", "latitude", "longitude", "samples"]
    assert world_map.location_summary(table).height == 0


def test_the_positions_of_a_metadata_copy(tmp_path):
    """The command line gives the directory of a copy, not a frame."""
    frame = images().collect()
    copy = tmp_path / "copy"
    copy.mkdir()
    frame.write_parquet(copy / "train-00000-of-00001.parquet")
    info = {
        "source": "somewhere",
        "revision": None,
        "num_rows": frame.height,
        "shards": [["train-00000-of-00001.parquet", frame.height]],
        "columns": frame.columns,
    }
    (copy / metadata.INFO_FILE).write_text(json.dumps(info), encoding="utf-8")
    assert world_map.sample_locations(copy).equals(world_map.sample_locations(images()))
    assert world_map.sample_locations(str(copy), decimals=None).height == 5


def test_the_summary_of_the_positions_of_each_source():
    table = world_map.location_summary(LOCATIONS)
    assert table.columns == [
        "dataset",
        "samples_with_position",
        "positions",
        "latitude_min",
        "latitude_max",
        "longitude_min",
        "longitude_max",
    ]
    # The source with the most images that have a position comes first.
    assert table["dataset"].to_list() == ["whoi", "zooscan", "global_uvp5", "flowcamnet", "uvp6net", "jedioceans"]
    assert table.row(1) == ("zooscan", 15, 2, 43.6, 43.7, 7.3, 7.4)
    assert table.row(0) == ("whoi", 100, 1, 41.3, 41.3, -70.6, -70.6)
    assert int(table["positions"].sum()) == LOCATIONS.height


# ----------------------------------------------------------------------------------------
# The frame of the map
# ----------------------------------------------------------------------------------------


def test_the_frame_is_the_box_of_the_positions_without_a_margin():
    assert world_map.map_extent(LOCATIONS) == BOX
    # The box of the published positions, 2.3 times as wide as it is high, is kept as it is.
    published = positions([("uvp6net", -64.36, -179.53, 1), ("global_uvp5", 89.92, 178.93, 1)])
    assert world_map.map_extent(published) == (-179.53, 178.93, -64.36, 89.92)


def test_no_position_or_a_single_one_is_drawn_on_the_whole_globe():
    assert world_map.map_extent(positions([])) == (-180.0, 180.0, -90.0, 90.0)
    assert world_map.map_extent(positions([("whoi", 41.3, -70.6, 5)])) == (-180.0, 180.0, -90.0, 90.0)
    assert world_map.map_extent(positions([("whoi", 41.3, -70.6, 5), ("zooscan", 41.3, -70.6, 5)])) == (
        -180.0,
        180.0,
        -90.0,
        90.0,
    )


def test_a_box_too_flat_or_too_narrow_to_draw_is_grown_on_its_short_side():
    # Along a parallel: 200 degrees wide and no height. Four times as wide as high, about the parallel.
    assert world_map.map_extent(positions([("a", 10.0, -100.0, 1), ("a", 10.0, 100.0, 1)])) == (-100.0, 100.0, -15.0, 35.0)
    # Along a meridian: 120 degrees high and no width. Half as wide as high, about the meridian.
    assert world_map.map_extent(positions([("a", -60.0, 10.0, 1), ("a", 60.0, 10.0, 1)])) == (-20.0, 40.0, -60.0, 60.0)
    # Nearly so: a transect half a degree wide.
    west, east, south, north = world_map.map_extent(positions([("a", -40.0, 10.0, 1), ("a", 40.0, 10.5, 1)]))
    assert (south, north) == (-40.0, 40.0)
    assert (west, east) == pytest.approx((-9.75, 30.25))
    assert (east - west) / (north - south) == pytest.approx(0.5)


def test_a_grown_box_stays_on_the_globe():
    # Next to the pole the missing height is taken below; next to the date line the missing width to the west.
    assert world_map.map_extent(positions([("a", 89.0, -170.0, 1), ("a", 89.5, 170.0, 1)])) == (-170.0, 170.0, 5.0, 90.0)
    assert world_map.map_extent(positions([("a", -80.0, 179.0, 1), ("a", 80.0, 179.5, 1)])) == (100.0, 180.0, -80.0, 80.0)
    # A box that would need more than the globe has is cut to it.
    west, east, south, north = world_map.map_extent(positions([("a", -89.0, 0.0, 1), ("a", 89.0, 0.0, 1), ("a", 0.0, 1.0, 1)]))
    assert (south, north) == (-89.0, 89.0) and -180.0 <= west < east <= 180.0
    assert east - west == pytest.approx(89.0)


def test_a_box_within_the_proportions_is_never_changed():
    for width, height in ((4.0, 1.0), (0.5, 1.0), (2.3, 1.0), (1.0, 1.0)):
        box = positions([("a", 0.0, 0.0, 1), ("a", 10.0 * height, 10.0 * width, 1)])
        assert world_map.map_extent(box) == (0.0, 10.0 * width, 0.0, 10.0 * height)
    assert world_map.FRAME_PROPORTIONS == (0.5, 4.0)


# ----------------------------------------------------------------------------------------
# Colours and legend
# ----------------------------------------------------------------------------------------


def test_the_six_sources_of_the_figure_have_the_colours_measured_on_it():
    assert world_map.COLORS == PAPER_COLORS
    assert (world_map.LAND_COLOR, world_map.OCEAN_COLOR) == ("#fff0f5", "#f5f7fa")
    assert len(set(world_map.COLORS.values())) == 6


def test_the_legend_is_in_the_alphabetical_order_of_the_names_as_in_the_paper():
    assert world_map.legend_order(LOCATIONS) == list(zip(sorted(PAPER_COLORS), PAPER_LEGEND, strict=True))
    # Letter case does not decide, and a source that is not in the registry keeps its key as its name.
    other = positions([("zooscan", 1.0, 1.0, 1), ("alpha", 2.0, 2.0, 1), ("Beta", 3.0, 3.0, 1), ("whoi", 4.0, 4.0, 1)])
    assert world_map.legend_order(other) == [
        ("alpha", "alpha"),
        ("Beta", "Beta"),
        ("whoi", "WHOI-plankton"),
        ("zooscan", "ZooScanNet"),
    ]
    assert world_map.legend_order(positions([])) == []


# ----------------------------------------------------------------------------------------
# Figure 1 on the plain grid
# ----------------------------------------------------------------------------------------


def test_every_source_is_one_layer_of_markers_in_its_colour_in_the_order_of_the_legend(tmp_path):
    figure = world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.png", basemap=False, width=4.0, dpi=50)
    (axis,) = figure.axes
    layers = scatters(axis)
    assert [layer.get_label() for layer in layers] == PAPER_LEGEND
    assert [matplotlib.colors.to_hex(layer.get_facecolor()[0], keep_alpha=True) for layer in layers] == [
        color + "ff"
        for color in PAPER_COLORS.values()  # opaque
    ]
    assert [len(layer.get_offsets()) for layer in layers] == [1, 1, 1, 1, 1, 2]
    assert sorted(map(tuple, layers[-1].get_offsets().tolist())) == [(7.3, 43.7), (7.4, 43.6)]  # longitude across, latitude up
    for layer in layers:
        assert layer.get_linewidths().tolist() == [0]  # no edge
        assert layer.get_rasterized()  # one layer of pixels in a vector file, as in the paper's
        assert layer.get_zorder() == 2
    assert Image.open(tmp_path / "figure1.png").format == "PNG"


@pytest.mark.parametrize("width", [4.0, 13.24])
def test_every_marker_is_the_same_size_a_fixed_share_of_the_width_of_the_map(width):
    figure = world_map.plot_figure1(LOCATIONS, basemap=False, width=width)
    try:
        sizes = {size for layer in scatters(figure.axes[0]) for size in layer.get_sizes().tolist()}
        assert len(sizes) == 1  # where a source sampled, not how much: 100 images and 1 image are the same marker
        diameter = math.sqrt(sizes.pop())  # in points; the map is ``width`` inches of 72 points
        assert diameter / (width * 72) == pytest.approx(0.0048)
    finally:
        plt.close(figure)


def test_a_marker_size_can_be_given():
    figure = world_map.plot_figure1(LOCATIONS, basemap=False, point_size=9.0, width=4.0)
    try:
        assert {size for layer in scatters(figure.axes[0]) for size in layer.get_sizes().tolist()} == {9.0}
    finally:
        plt.close(figure)


def test_the_legend_of_the_figure(tmp_path):
    figure = world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.png", basemap=False, width=8.0, dpi=50)
    (axis,) = figure.axes
    legend = axis.get_legend()
    assert legend.get_title().get_text() == "Dataset"
    assert [text.get_text() for text in legend.get_texts()] == PAPER_LEGEND
    # The title is 1.2 times the entries, as measured on the page.
    assert legend.get_title().get_fontsize() == pytest.approx(10.0)
    assert [text.get_fontsize() for text in legend.get_texts()] == pytest.approx([10.0 / 1.2] * 6)
    # Its markers are 1.6 times those of the map across.
    marker = scatters(axis)[0].get_sizes()[0]
    assert [handle.get_sizes()[0] for handle in legend.legend_handles] == pytest.approx([marker * 1.6**2] * 6)
    # In the lower left corner of the map, in matplotlib's default frame.
    figure.draw_without_rendering()
    box, frame = axis.get_window_extent(), legend.get_window_extent()
    assert 0 < frame.x0 - box.x0 < 0.05 * box.width
    assert 0 < frame.y0 - box.y0 < 0.05 * box.width
    assert frame.x1 < box.x0 + 0.5 * box.width
    assert legend.get_frame_on() and legend.get_frame().get_alpha() == 0.8


def test_the_plain_map_is_framed_by_the_box_of_the_positions(tmp_path):
    figure = world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.png", basemap=False, width=4.0, dpi=50)
    (axis,) = figure.axes
    assert type(axis).__name__ == "Axes"
    assert axis.get_xlim() == (BOX[0], BOX[1]) and axis.get_ylim() == (BOX[2], BOX[3])
    assert (axis.get_xlabel(), axis.get_ylabel()) == ("Longitude", "Latitude")
    assert matplotlib.colors.to_hex(axis.get_facecolor()) == "#f5f7fa"
    # The map is 4 inches wide and as high as the box asks; the figure has room around it for the tick labels.
    width, height = figure.get_size_inches()
    box = axis.get_position()
    assert box.width * width == pytest.approx(4.0)
    assert box.height * height == pytest.approx(4.0 * 124 / 320)
    assert width > 4.0 and height > 4.0 * 124 / 320


def test_a_source_without_a_colour_of_its_own_still_gets_one():
    table = positions([("planktoscope", 1.0, 1.0, 1), ("whoi", 2.0, 3.0, 1), ("isiisnet", 4.0, 5.0, 1)])
    figure = world_map.plot_figure1(table, basemap=False, width=4.0)
    try:
        colors = {layer.get_label(): matplotlib.colors.to_hex(layer.get_facecolor()[0]) for layer in scatters(figure.axes[0])}
        assert colors["WHOI-plankton"] == "#ccebc5"
        assert len(set(colors.values())) == 3
        assert not {colors["PlanktoScope"], colors["ISIISNet"]} & set(PAPER_COLORS.values())
    finally:
        plt.close(figure)


def test_a_map_without_any_position_is_the_empty_globe(tmp_path):
    figure = world_map.plot_figure1(positions([]), tmp_path / "empty.png", basemap=False, width=4.0, dpi=50)
    (axis,) = figure.axes
    assert scatters(axis) == [] and axis.get_legend() is None
    assert axis.get_xlim() == (-180.0, 180.0) and axis.get_ylim() == (-90.0, 90.0)
    assert (tmp_path / "empty.png").stat().st_size > 0


def test_a_width_that_is_not_a_width_is_refused(tmp_path):
    for width in (0, -3.0):
        with pytest.raises(ValueError, match="`width` is the width of the map in inches and must be positive"):
            world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.png", basemap=False, width=width)
    assert not (tmp_path / "figure1.png").exists()


@pytest.fixture
def another_backend():
    """A backend that is not Agg for the length of a test, to see that saving a figure does not change it."""
    previous = matplotlib.get_backend()
    matplotlib.use("svg")
    yield "svg"
    matplotlib.use(previous)


def test_saving_the_figure_leaves_the_session_alone(tmp_path, another_backend):
    before = plt.get_fignums()
    figure = world_map.plot_figure1(LOCATIONS, tmp_path / "new" / "figure1.png", basemap=False, width=4.0, dpi=50)
    assert (tmp_path / "new" / "figure1.png").stat().st_size > 0
    assert matplotlib.get_backend() == another_backend
    assert plt.get_fignums() == before
    assert not hasattr(figure, "number")
    shown = world_map.plot_figure1(LOCATIONS, basemap=False, width=4.0)
    try:
        assert shown.number in plt.get_fignums()  # a figure that is not saved is one of pyplot, to be shown
    finally:
        plt.close(shown)


def test_the_figure_is_drawn_with_the_defaults_of_matplotlib_whatever_the_local_settings(tmp_path):
    """The paper's legend is in DejaVu Sans in the default frame; a matplotlibrc must not change the file."""
    local = {"font.family": "serif", "legend.frameon": False, "legend.fontsize": 20, "axes.facecolor": "black"}
    with matplotlib.rc_context(local):
        figure = world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.pdf", basemap=False, width=4.0, dpi=50)
    legend = figure.axes[0].get_legend()
    assert legend.get_frame_on()
    assert legend.get_texts()[0].get_fontsize() == pytest.approx(10.0 / 1.2)
    data = (tmp_path / "figure1.pdf").read_bytes()
    assert b"DejaVuSans" in data and b"DejaVuSerif" not in data


@pytest.mark.parametrize("suffix", [".png", ".pdf", ".svg"])
def test_the_plain_map_drawn_again_is_the_same_file(tmp_path, monkeypatch, suffix):
    """A rerun gives the file again, byte for byte, in the three formats, whenever it is made.

    matplotlib reads the time it writes into a PDF or an SVG from SOURCE_DATE_EPOCH where it is
    set: two values stand for two runs at two different times. The second run is under a local
    matplotlibrc, which must not show either.
    """
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "86400")
    world_map.plot_figure1(LOCATIONS, tmp_path / "first" / f"figure1{suffix}", basemap=False, width=4.0, dpi=50)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    with matplotlib.rc_context({"font.family": "serif", "svg.hashsalt": "local", "savefig.facecolor": "black"}):
        world_map.plot_figure1(LOCATIONS, tmp_path / "second" / f"figure1{suffix}", basemap=False, width=4.0, dpi=50)
    first = (tmp_path / "first" / f"figure1{suffix}").read_bytes()
    assert len(first) > 1000
    assert first == (tmp_path / "second" / f"figure1{suffix}").read_bytes()


def test_the_markers_of_a_vector_file_are_one_layer_of_pixels(tmp_path):
    world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.pdf", basemap=False, width=4.0, dpi=100)
    data = (tmp_path / "figure1.pdf").read_bytes()
    assert data.count(b"/SMask") == 1  # one image with its transparency, for the six sources
    widths = [int(width) for width in re.findall(rb"/Width (\d+)", data)]
    # At most the 400 px of a 4 inch map at 100 dpi, and nearly that: the markers reach its four edges.
    assert widths and max(widths) <= 400 + 2 and max(widths) > 360


# ----------------------------------------------------------------------------------------
# The base map, without the network
# ----------------------------------------------------------------------------------------


@pytest.fixture
def no_natural_earth(monkeypatch, tmp_path) -> list[str]:
    """cartopy without a Natural Earth file, with an empty cache of shapes and without a network.

    Returns the addresses cartopy tried to download, which the test can read afterwards. The
    guard of tests/conftest.py does not cover ``urllib``, which is what cartopy downloads with.
    """
    pytest.importorskip("cartopy")
    import cartopy.feature
    import cartopy.io

    attempts: list[str] = []

    def refuse(url, *args, **kwargs):
        attempts.append(url)
        raise urllib.error.URLError("no network in a test")

    monkeypatch.setitem(cartopy.config, "data_dir", tmp_path / "cartopy-data")
    monkeypatch.setitem(cartopy.config, "pre_existing_data_dir", tmp_path / "cartopy-pre-existing")
    monkeypatch.setattr(cartopy.feature, "_NATURAL_EARTH_GEOM_CACHE", {})
    monkeypatch.setattr(cartopy.io, "urlopen", refuse)
    return attempts


def natural_earth(root: Path, layers=world_map.NATURAL_EARTH_LAYERS) -> Path:
    """Shapefiles of one rectangle each, laid out as cartopy lays out the Natural Earth ones."""
    shapefile = pytest.importorskip("shapefile")
    ring = [[-20, -30], [-20, 30], [40, 30], [40, -30], [-20, -30]]
    for category, name in layers:
        folder = root / "shapefiles" / "natural_earth" / category
        folder.mkdir(parents=True, exist_ok=True)
        kind = shapefile.POLYGON if name == "land" else shapefile.POLYLINE
        with shapefile.Writer(str(folder / f"ne_{world_map.NATURAL_EARTH_SCALE}_{name}"), shapeType=kind) as writer:
            writer.field("name", "C")
            if name == "land":
                writer.poly([ring])
            else:
                writer.line([ring])
            writer.record("a rectangle")
    return root


def test_the_base_map_puts_the_markers_over_the_land_and_under_the_coastlines_and_borders(no_natural_earth, tmp_path):
    import cartopy
    import cartopy.crs as ccrs
    from cartopy.mpl.feature_artist import FeatureArtist

    files = natural_earth(tmp_path / "natural-earth")
    settings = dict(cartopy.config)
    figure = world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.png", width=8.0, dpi=50, natural_earth_dir=files)

    assert no_natural_earth == []  # nothing was asked of the network
    assert dict(cartopy.config) == settings  # and the directory was used for this call only
    (axis,) = figure.axes
    assert type(axis).__name__ == "GeoAxes"
    assert isinstance(axis.projection, ccrs.PlateCarree)
    assert axis.get_extent(ccrs.PlateCarree()) == pytest.approx(BOX)
    assert matplotlib.colors.to_hex(axis.get_facecolor()) == "#f5f7fa"

    layers = [child for child in axis.get_children() if isinstance(child, FeatureArtist)]
    drawn = [(layer._feature.name, layer.get_zorder()) for layer in layers]
    assert drawn == [("land", 1), ("coastline", 3), ("admin_0_boundary_lines_land", 3)]
    assert {layer.get_zorder() for layer in scatters(axis)} == {2}
    styles = {layer._feature.name: layer._feature.kwargs for layer in layers}
    assert styles["land"]["facecolor"] == "#fff0f5"
    assert (styles["coastline"]["linewidth"], styles["admin_0_boundary_lines_land"]["linewidth"]) == (0.5, 0.3)
    assert {layer._feature.scale for layer in layers} == {"110m"}

    # The map fills the figure: no margin around the box of the positions.
    assert axis.get_position().bounds == pytest.approx((0.0, 0.0, 1.0, 1.0))
    assert figure.get_size_inches().tolist() == pytest.approx([8.0, 8.0 * 124 / 320])
    # Saved with a margin of 0.02 inch: 400 px by 155 px of map at 50 dpi, and 1 px on each side.
    width, height = Image.open(tmp_path / "figure1.png").size
    assert abs(width - 402) <= 1 and abs(height - 157) <= 1


@pytest.mark.parametrize("suffix", [".png", ".pdf", ".svg"])
def test_the_map_with_its_base_map_drawn_again_is_the_same_file(no_natural_earth, tmp_path, monkeypatch, suffix):
    """The same as for the plain map, with the land, the coastlines and the borders: the same files, the same map."""
    files = natural_earth(tmp_path / "natural-earth")
    written = []
    for moment in ("86400", "1700000000"):
        monkeypatch.setenv("SOURCE_DATE_EPOCH", moment)
        written.append(tmp_path / moment / f"figure1{suffix}")
        figure = world_map.plot_figure1(LOCATIONS, written[-1], width=4.0, dpi=50, natural_earth_dir=files)
        assert type(figure.axes[0]).__name__ == "GeoAxes"
    first, second = (path.read_bytes() for path in written)
    assert len(first) > 1000
    assert first == second
    assert no_natural_earth == []


def test_the_default_map_has_the_width_of_the_raster_of_the_paper(no_natural_earth, tmp_path):
    parameters = inspect.signature(world_map.plot_figure1).parameters
    assert parameters["dpi"].default == 300
    assert parameters["width"].default * parameters["dpi"].default == pytest.approx(3973)
    assert parameters["basemap"].default is True and parameters["point_size"].default is None
    figure = world_map.plot_figure1(
        LOCATIONS, tmp_path / "figure1.png", natural_earth_dir=natural_earth(tmp_path / "natural-earth")
    )
    assert figure.get_size_inches()[0] * 300 == pytest.approx(3973)
    width, _ = Image.open(tmp_path / "figure1.png").size
    assert abs(width - (3973 + 12)) <= 1  # the map and 0.02 inch on each side
    assert no_natural_earth == []


@pytest.mark.filterwarnings("ignore:Downloading")
def test_without_the_files_and_without_a_network_the_plain_map_is_drawn_and_a_warning_says_why(
    no_natural_earth, tmp_path, caplog
):
    with caplog.at_level(logging.WARNING, logger="planktonzilla.paper.world_map"):
        figure = world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.png", width=3.0, dpi=50)
    # One attempt, for the first layer. The address is cartopy's: only the file name is decided here.
    (attempt,) = no_natural_earth
    assert attempt.endswith("/ne_110m_land.zip")
    (axis,) = figure.axes
    assert type(axis).__name__ == "Axes"
    assert [layer.get_label() for layer in scatters(axis)] == PAPER_LEGEND  # the same points, on a grid
    assert (tmp_path / "figure1.png").stat().st_size > 0
    (warning,) = [record.getMessage() for record in caplog.records if record.name == "planktonzilla.paper.world_map"]
    assert "could not be read or downloaded (URLError" in warning
    assert "at the layer ne_110m_land)" in warning
    assert "drawing without a base map" in warning
    # The host the warning names is the one cartopy tried, and the directory the one it would have filled.
    assert urllib.parse.urlsplit(attempt).netloc in warning and str(tmp_path / "cartopy-data") in warning
    assert "natural_earth_dir" in warning and "CARTOPY_DATA_DIR" in warning and "basemap=False" in warning


@pytest.mark.filterwarnings("ignore:Downloading")
def test_a_directory_that_lacks_a_layer_is_not_half_a_base_map(no_natural_earth, tmp_path, caplog):
    files = natural_earth(tmp_path / "natural-earth", layers=world_map.NATURAL_EARTH_LAYERS[:1])  # the land alone
    with caplog.at_level(logging.WARNING, logger="planktonzilla.paper.world_map"):
        figure = world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.png", width=3.0, dpi=50, natural_earth_dir=files)
    (attempt,) = no_natural_earth  # the land was read from the directory; the first layer it lacks was asked for
    assert attempt.endswith("/ne_110m_coastline.zip")
    assert type(figure.axes[0]).__name__ == "Axes"
    (warning,) = [record.getMessage() for record in caplog.records if "drawing without a base map" in record.getMessage()]
    assert "at the layer ne_110m_coastline)" in warning  # the layer that is missing, not the one that was read


@pytest.mark.filterwarnings("ignore:Downloading")
def test_a_download_that_is_not_an_archive_is_not_a_base_map_either(no_natural_earth, tmp_path, monkeypatch, caplog):
    import cartopy.io

    monkeypatch.setattr(cartopy.io, "urlopen", lambda url: io.BytesIO(b"<html>a captive portal</html>"))
    with caplog.at_level(logging.WARNING, logger="planktonzilla.paper.world_map"):
        figure = world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.png", width=3.0, dpi=50)
    assert type(figure.axes[0]).__name__ == "Axes"
    assert any("BadZipFile" in record.getMessage() for record in caplog.records)
    assert not list((tmp_path / "cartopy-data").rglob("*.shp"))


def cut_short(files: Path) -> None:
    """The land, as a download that stopped leaves it: the header and the start of the first shape."""
    path = files / "shapefiles" / "natural_earth" / "physical" / "ne_110m_land.shp"
    path.write_bytes(path.read_bytes()[:120])


def without_its_table(files: Path) -> None:
    """The land without its .dbf, as a copy made by hand of the .shp alone leaves it."""
    (files / "shapefiles" / "natural_earth" / "physical" / "ne_110m_land.dbf").unlink()


def without_its_index(files: Path) -> None:
    (files / "shapefiles" / "natural_earth" / "physical" / "ne_110m_land.shx").unlink()


def half_a_header(files: Path) -> None:
    path = files / "shapefiles" / "natural_earth" / "physical" / "ne_110m_land.shp"
    path.write_bytes(path.read_bytes()[:50])


def an_empty_table_of_the_borders(files: Path) -> None:
    """The last layer read, so that the two before it were read whole."""
    (files / "shapefiles" / "natural_earth" / "cultural" / "ne_110m_admin_0_boundary_lines_land.dbf").write_bytes(b"")


@pytest.mark.parametrize(
    ("damage", "error", "layer"),
    [
        (cut_short, "ShapefileException", "ne_110m_land"),
        (without_its_table, "ShapefileException", "ne_110m_land"),
        (without_its_index, "ShapefileException", "ne_110m_land"),
        (half_a_header, "error: unpack requires a buffer", "ne_110m_land"),  # a struct.error, which is no OSError
        (an_empty_table_of_the_borders, "error: unpack requires a buffer", "ne_110m_admin_0_boundary_lines_land"),
    ],
)
def test_files_that_are_there_and_cannot_be_read_are_not_a_base_map_either(
    no_natural_earth, tmp_path, caplog, damage, error, layer
):
    """A damaged copy ends in the plain map and one warning, as a missing one does, not in an error of pyshp.

    cartopy finds the file, so it downloads nothing, and the library it reads shapefiles with
    raises an error that is neither an ``OSError`` nor a ``BadZipFile``: it used to end the
    drawing. Most such errors do not name the file (that of a .shp cut short does), so the
    warning names the layer and the directory that was read.
    """
    files = natural_earth(tmp_path / "natural-earth")
    damage(files)
    with caplog.at_level(logging.WARNING, logger="planktonzilla.paper.world_map"):
        figure = world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.png", width=3.0, dpi=50, natural_earth_dir=files)
    assert no_natural_earth == []  # the file is there: nothing was asked of the network
    (axis,) = figure.axes
    assert type(axis).__name__ == "Axes"
    assert [layer.get_label() for layer in scatters(axis)] == PAPER_LEGEND  # the same points, on a grid
    assert (tmp_path / "figure1.png").stat().st_size > 0
    (warning,) = [record.getMessage() for record in caplog.records if record.name == "planktonzilla.paper.world_map"]
    assert f"could not be read or downloaded ({error}" in warning
    assert f"at the layer {layer})" in warning
    assert f"cartopy looks for them in {files} first, then in " in warning  # the directory that holds the damaged copy
    assert "drawing without a base map" in warning and "a damaged one has to be removed first" in warning


def test_a_damaged_copy_leaves_the_settings_of_cartopy_as_they_were(no_natural_earth, tmp_path):
    import cartopy

    files = natural_earth(tmp_path / "natural-earth")
    cut_short(files)
    settings = dict(cartopy.config)
    world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.png", width=3.0, dpi=50, natural_earth_dir=files)
    assert dict(cartopy.config) == settings


def test_without_cartopy_the_plain_map_is_drawn(monkeypatch, tmp_path, caplog):
    monkeypatch.setitem(sys.modules, "cartopy", None)  # what `import cartopy` finds where it is not installed
    with caplog.at_level(logging.WARNING, logger="planktonzilla.paper.world_map"):
        figure = world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.png", width=3.0, dpi=50)
    assert type(figure.axes[0]).__name__ == "Axes"
    assert any("cartopy is not installed" in record.getMessage() for record in caplog.records)


def test_the_plain_map_asked_for_touches_neither_cartopy_nor_the_network(no_natural_earth, tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="planktonzilla.paper.world_map"):
        world_map.plot_figure1(LOCATIONS, tmp_path / "figure1.png", basemap=False, width=3.0, dpi=50)
    assert no_natural_earth == []
    assert not [record for record in caplog.records if record.name == "planktonzilla.paper.world_map"]


def test_the_functions_the_command_line_calls_keep_their_parameters():
    def parameters(function):
        return {name: parameter.kind for name, parameter in inspect.signature(function).parameters.items()}

    positional, keyword = inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
    assert parameters(world_map.sample_locations) == {"metadata": positional, "decimals": keyword}
    assert inspect.signature(world_map.sample_locations).parameters["decimals"].default == 2
    assert parameters(world_map.location_summary) == {"locations": positional}
    assert parameters(world_map.plot_figure1) == {
        "locations": positional,
        "path": positional,
        "basemap": keyword,
        "point_size": keyword,
        "dpi": keyword,
        "width": keyword,
        "natural_earth_dir": keyword,
    }
