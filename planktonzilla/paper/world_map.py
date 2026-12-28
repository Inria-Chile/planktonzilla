"""
(c) Inria

Figure 1 of the paper: where the samples of the composite were taken, by source dataset.

"Only constituent datasets with publicly available geographic metadata are shown": six of the
fifteen sources carry usable coordinates in the published dataset (GlobalUVP5Net for 69% of its
images, WHOI-plankton and JEDI at one fixed station each, ZooScanNet, UVP6Net and FlowCAMNet).
PlanktoScope has the two columns filled with NaN and is, like the paper's figure, not drawn.

No script of the figure is published, so its look was measured on the PDF (the marker layer is
a 3973 x 1710 raster over a vector map) and is reproduced as follows:

- an equirectangular map (cartopy's PlateCarree) whose frame is the bounding box of the points,
  with no margin: the raster has the aspect of that box to 2 parts in 100,000;
- one marker per distinct position of a source, all the same size, opaque and without an edge,
  0.48% of the map's width across: the figure shows where each source sampled, not how much;
- the six sources in the six colours :data:`COLORS` (entries of ColorBrewer's Set3, in no order
  that a palette would give, hence a fixed table), drawn in the order of the legend, so that a
  later source covers an earlier one;
- land ``#fff0f5`` and ocean ``#f5f7fa``, then the markers, then coastlines and country borders
  over them (Natural Earth at 1:110m);
- the legend "Dataset" at the lower left, in matplotlib's default frame and font, its title 1.2
  times its entries and its markers 1.6 times those of the map.

Only proportions can be measured on a page. The scale is an estimate: a map 13.24 in wide makes
the raster's 3973 px 300 dpi, the legend's entries 8.33 pt under a title of 10 pt (matplotlib's
"small" and its default), and the lines 0.5 pt and 0.3 pt, which are the widths of the map in
the repository's notebook ``02. Sampling_world_map.ipynb``. A map 15.89 in wide at 250 dpi with
entries of 10 pt fits the page as well; the two give the same picture.

The base map needs cartopy, a development dependency, and three Natural Earth layers (land,
coastline and country borders, 0.75 MB together) that cartopy downloads the first time into
``cartopy.config['data_dir']`` (``~/.local/share/cartopy`` unless ``XDG_DATA_HOME`` is set). A
directory that already holds them is named with ``natural_earth_dir`` or with the variable
``CARTOPY_DATA_DIR``. Without cartopy, without the files and a network to fetch them, with
files that cannot be read, or with ``basemap=False``, the same points are drawn on a plain
longitude/latitude grid; unless the plain map was asked for, a warning says why.
"""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl

from planktonzilla.paper.constants import SOURCE_BY_KEY
from planktonzilla.paper.figures import save_figure
from planktonzilla.paper.metadata import scan_metadata
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

# The colours of the paper's figure, by dataset key. A source without one gets a colour of
# matplotlib's ``tab20``.
COLORS = {
    "flowcamnet": "#8dd3c7",
    "global_uvp5": "#bc80bd",
    "jedioceans": "#bebada",
    "uvp6net": "#80b1d3",
    "whoi": "#ccebc5",
    "zooscan": "#b3de69",
}
LAND_COLOR = "#fff0f5"
OCEAN_COLOR = "#f5f7fa"

# Width in pixels of the marker layer of the paper's figure; at 300 dpi it is the default width of the map.
PAPER_RASTER_WIDTH = 3973
# Diameter of a marker as a share of the map's width (19 px of those 3973).
MARKER_DIAMETER = 0.0048
# How much larger the legend draws a marker.
LEGEND_MARKER_SCALE = 1.6
# The legend's title is 1.2 times its entries in the paper (4.14 pt and 3.45 pt on the page): matplotlib's
# default size for the title and its "small" for the entries.
LEGEND_TITLE_FONT_SIZE = 10.0
LEGEND_FONT_SIZE = LEGEND_TITLE_FONT_SIZE / 1.2
COASTLINE_WIDTH = 0.5
BORDER_WIDTH = 0.3
# The Natural Earth layers of the base map, as (category, name), at this scale.
NATURAL_EARTH_SCALE = "110m"
NATURAL_EARTH_LAYERS = (
    ("physical", "land"),
    ("physical", "coastline"),
    ("cultural", "admin_0_boundary_lines_land"),
)
WHOLE_GLOBE = (-180.0, 180.0, -90.0, 90.0)
# The least and the greatest width of the frame, in heights (degrees by degrees).
FRAME_PROPORTIONS = (0.5, 4.0)


def sample_locations(metadata: str | os.PathLike | pl.LazyFrame, *, decimals: int | None = 2) -> pl.DataFrame:
    """The distinct sampling positions of each source.

    Args:
        metadata: A metadata copy (:mod:`planktonzilla.paper.metadata`) or a lazy frame with
            ``dataset``, ``Latitude`` and ``Longitude``.
        decimals: Positions are rounded to this many decimal places (two: about a kilometre)
            before they are counted, which is what keeps a CTD cast or a station one point.
            ``None`` keeps the positions as they are stored. The picture is the same either
            way; the published dataset has 2,994 positions at two decimals and 3,610 unrounded.

    Returns:
        ``dataset``, ``latitude``, ``longitude`` and ``samples`` (images at that position),
        for the images whose coordinates are finite and on the globe. A missing coordinate is
        a null for some sources and a NaN for others; neither is a position.
    """
    frame = scan_metadata(metadata) if not isinstance(metadata, pl.LazyFrame) else metadata
    latitude, longitude = pl.col("Latitude"), pl.col("Longitude")
    rounded_latitude = latitude if decimals is None else latitude.round(decimals)
    rounded_longitude = longitude if decimals is None else longitude.round(decimals)
    return (
        frame.filter(latitude.is_finite() & longitude.is_finite())
        .filter(latitude.is_between(-90, 90) & longitude.is_between(-180, 180))
        .group_by(
            "dataset",
            rounded_latitude.alias("latitude"),
            rounded_longitude.alias("longitude"),
        )
        .agg(pl.len().alias("samples"))
        .sort("dataset", "latitude", "longitude")
        .collect()
    )


def location_summary(locations: pl.DataFrame) -> pl.DataFrame:
    """Per source: images with a position, distinct positions and the box they span."""
    return (
        locations.group_by("dataset")
        .agg(
            pl.col("samples").sum().alias("samples_with_position"),
            pl.len().alias("positions"),
            pl.col("latitude").min().alias("latitude_min"),
            pl.col("latitude").max().alias("latitude_max"),
            pl.col("longitude").min().alias("longitude_min"),
            pl.col("longitude").max().alias("longitude_max"),
        )
        .sort("samples_with_position", descending=True)
    )


def _grown(low: float, high: float, length: float, lower: float, upper: float) -> tuple[float, float]:
    """The interval ``[low, high]`` grown about its middle to ``length``, moved back inside ``[lower, upper]``."""
    grow = 0.5 * (length - (high - low))
    low, high = low - grow, high + grow
    if low < lower:
        low, high = lower, high + (lower - low)
    if high > upper:
        low, high = low - (high - upper), upper
    return max(low, lower), min(high, upper)


def map_extent(locations: pl.DataFrame) -> tuple[float, float, float, float]:
    """The frame of the map: ``(west, east, south, north)``, the bounding box of the positions.

    The paper's figure is framed by the box of its points, with no margin (its box is 2.3
    times as wide as it is high). Two cases have no usable box. A table without positions, or
    with a single one, gets the whole globe. A box flatter than 4:1 or narrower than 1:2, in
    degrees, is grown on its short side to that proportion: the positions of one transect
    would otherwise make a figure a hair thin, or hundreds of inches long.
    """
    if not locations.height:
        return WHOLE_GLOBE
    west, east = float(locations["longitude"].min()), float(locations["longitude"].max())
    south, north = float(locations["latitude"].min()), float(locations["latitude"].max())
    width, height = east - west, north - south
    if width <= 0 and height <= 0:
        return WHOLE_GLOBE
    narrowest, flattest = FRAME_PROPORTIONS
    if width > flattest * height:
        south, north = _grown(south, north, width / flattest, -90.0, 90.0)
    elif width < narrowest * height:
        west, east = _grown(west, east, narrowest * height, -180.0, 180.0)
    return west, east, south, north


def legend_order(locations: pl.DataFrame) -> list[tuple[str, str]]:
    """The sources of ``locations`` as ``(key, legend name)``, in the order of the paper's legend.

    That order is the alphabetical order of the names (FlowCAMNet, GlobalUVP5Net, JediOceans
    CPICS, UVP6Net, WHOI-plankton, ZooScanNet). It is also the order the sources are drawn in:
    where two markers overlap in the paper's figure, the later source is on top.
    """
    keys = locations["dataset"].unique().to_list()
    names = {key: SOURCE_BY_KEY[key].map_name if key in SOURCE_BY_KEY else key for key in keys}
    return sorted(names.items(), key=lambda item: (item[1].lower(), item[0]))


def _base_map(natural_earth_dir: str | os.PathLike | None):
    """The projection and the Natural Earth layers of the base map, or ``(None, ())`` when it cannot be drawn.

    cartopy reads a layer the first time it draws it, and downloads the file when it has no
    copy. Reading the layers here puts that moment, and its failure on a machine without a
    network or with a copy that cannot be read, before the figure exists: the caller then draws
    the plain grid instead of ending in a ``URLError`` halfway through ``savefig``.
    """
    try:
        import cartopy
        import cartopy.crs as ccrs
        from cartopy.feature import NaturalEarthFeature
    except ImportError:
        logger.warning("cartopy is not installed (it is in the `dev` dependency group): drawing without a base map.")
        return None, ()

    styles = {
        "land": {"facecolor": LAND_COLOR, "edgecolor": "none", "zorder": 1},
        "coastline": {"facecolor": "none", "edgecolor": "black", "linewidth": COASTLINE_WIDTH, "zorder": 3},
        "admin_0_boundary_lines_land": {"facecolor": "none", "edgecolor": "black", "linewidth": BORDER_WIDTH, "zorder": 3},
    }
    # A fixed scale: the stock cartopy features switch to finer files on a small extent, which
    # would be other files than the ones checked here.
    layers = tuple(
        NaturalEarthFeature(category, name, NATURAL_EARTH_SCALE, **styles[name]) for category, name in NATURAL_EARTH_LAYERS
    )
    previous = cartopy.config["pre_existing_data_dir"]
    if natural_earth_dir is not None:
        cartopy.config["pre_existing_data_dir"] = str(natural_earth_dir)
    reading = ""
    try:
        for (_, name), layer in zip(NATURAL_EARTH_LAYERS, layers, strict=True):
            reading = f"ne_{NATURAL_EARTH_SCALE}_{name}"
            layer.geometries()  # reads the file, fetching it first when cartopy has no copy, and keeps the shapes
    # Whatever kept a layer from being read, the points are still worth drawing. The causes have no
    # common type: a file that is absent and cannot be fetched is an OSError, a download that is not
    # an archive a BadZipFile, and a copy cut short, or left without its .dbf or .shx, is an error of
    # the library cartopy reads shapefiles with (pyshp's ShapefileException or a struct.error; fiona
    # has its own where it is installed). Such an error does not always name the file, so the warning names
    # the layer that was being read and the directories cartopy looks in, the caller's first.
    except Exception as error:
        given = cartopy.config["pre_existing_data_dir"]  # still the caller's directory here, or CARTOPY_DATA_DIR
        looked_in = f"{given} first, then in {cartopy.config['data_dir']}" if given else str(cartopy.config["data_dir"])
        logger.warning(
            f"The Natural Earth files of the base map could not be read or downloaded ({type(error).__name__}: {error}, "
            f"at the layer {reading}): drawing without a base map. cartopy looks for them in {looked_in}, where it "
            "fetches them once from naturalearth.s3.amazonaws.com, and never replaces a copy it finds, readable or "
            "not: a damaged one has to be removed first. `natural_earth_dir`, or the variable CARTOPY_DATA_DIR, names "
            "a directory that already holds them, and `basemap=False` asks for the plain map without this warning."
        )
        return None, ()
    finally:
        cartopy.config["pre_existing_data_dir"] = previous
    return ccrs.PlateCarree(), layers


def _new_figure(figsize: tuple[float, float], *, interactive: bool):
    """A figure of that size: a pyplot one to show, or a detached one to save.

    A figure that is only saved does not go through pyplot, so that saving a file neither
    changes the backend of the caller's session nor leaves a figure open in it.
    """
    if interactive:
        import matplotlib.pyplot as plt

        return plt.figure(figsize=figsize)
    from matplotlib.figure import Figure

    return Figure(figsize=figsize)


def plot_figure1(
    locations: pl.DataFrame,
    path: str | os.PathLike | None = None,
    *,
    basemap: bool = True,
    point_size: float | None = None,
    dpi: int = 300,
    width: float = PAPER_RASTER_WIDTH / 300,
    natural_earth_dir: str | os.PathLike | None = None,
):
    """Draw Figure 1.

    Args:
        locations: The table of :func:`sample_locations`.
        path: Where to save it; the extension picks the format. In a ``.pdf`` the map is
            vector and the markers one raster layer, as in the paper. ``None`` -> not saved.
        basemap: Draw land, coastlines and country borders with cartopy. When cartopy or its
            Natural Earth files cannot be had, this falls back to a plain grid, with a warning.
        point_size: Marker area in points squared; every position gets the same. ``None`` ->
            the paper's, a diameter of 0.48% of the map's width (20.9 for the default width).
        dpi: Resolution of a raster output, and of the marker layer of a vector one.
        width: Width of the map in inches; the default is 13.24, the 3973 px of the paper's
            marker layer at 300 dpi. Its height follows from the box of the positions.
        natural_earth_dir: A directory that already holds the Natural Earth shapefiles, laid
            out as cartopy does (``shapefiles/natural_earth/physical/ne_110m_land.shp``, ...).
            It is used for this call only and nothing is downloaded when it has the files.

    Returns:
        The matplotlib figure.
    """
    import matplotlib
    from matplotlib import style

    if width <= 0:
        raise ValueError(f"`width` is the width of the map in inches and must be positive, got {width}.")
    crs, layers = _base_map(natural_earth_dir) if basemap else (None, ())
    west, east, south, north = map_extent(locations)
    height = width * (north - south) / (east - west)
    # The plain grid needs room around the map for its tick labels; the base map fills the figure.
    left, bottom, right, top = (0.0, 0.0, 0.0, 0.0) if crs is not None else (0.7, 0.55, 0.3, 0.25)
    box = (
        left / (left + width + right),
        bottom / (bottom + height + top),
        width / (left + width + right),
        height / (bottom + height + top),
    )
    size = point_size if point_size is not None else (MARKER_DIAMETER * width * 72.0) ** 2

    # matplotlib's own defaults, whatever the local matplotlibrc says: the paper's figure has them
    # (DejaVu Sans, the default legend frame), so the picture is the same under any local settings.
    # save_figure then keeps the time of the call out of a .png, .pdf or .svg: a rerun in the same
    # environment (and with the same Natural Earth files) gives the file again, byte for byte.
    with style.context("default"):
        figure = _new_figure((left + width + right, bottom + height + top), interactive=path is None)
        if crs is not None:
            axis = figure.add_axes(box, projection=crs)
            axis.set_extent((west, east, south, north), crs=crs)
            axis.set_facecolor(OCEAN_COLOR)
            for layer in layers:
                axis.add_feature(layer)
            transform = {"transform": crs}
        else:
            axis = figure.add_axes(box)
            axis.set_facecolor(OCEAN_COLOR)
            axis.set_xlim(west, east)
            axis.set_ylim(south, north)
            axis.grid(color="#d0d0d0", linewidth=0.4)
            axis.set_axisbelow(True)
            axis.set_xlabel("Longitude")
            axis.set_ylabel("Latitude")
            transform = {}

        fallback = matplotlib.colormaps["tab20"]
        entries = legend_order(locations)
        for index, (key, name) in enumerate(entries):
            points = locations.filter(pl.col("dataset") == key)
            axis.scatter(
                points["longitude"].to_numpy(),
                points["latitude"].to_numpy(),
                s=size,
                color=COLORS.get(key, fallback(index % 20)),
                linewidths=0,
                label=name,
                # Above the land (1), below the coastlines and borders (3); one layer of pixels in a vector file.
                zorder=2,
                rasterized=True,
                **transform,
            )
        if entries:
            axis.legend(
                title="Dataset",
                loc="lower left",
                fontsize=LEGEND_FONT_SIZE,
                title_fontsize=LEGEND_TITLE_FONT_SIZE,
                markerscale=LEGEND_MARKER_SCALE,
            )

        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_figure(figure, path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    return figure
