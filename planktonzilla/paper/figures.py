"""
(c) Inria

How the figures of the paper are written to a file, so that the same picture is the same file.

matplotlib puts the time of the call into two of the formats a figure is asked for: a PDF
carries it as ``/CreationDate`` and an SVG as ``<dc:date>``. An SVG also names its clip paths,
markers and embedded images after a salt drawn at random on every call. A figure written twice would so
differ in bytes that say nothing about the picture. :func:`save_figure` leaves the date out and
fixes the salt; a raster (``.png``, ``.jpg``, ``.tif``, ``.webp``) holds neither.

What holds with it: drawn again from the same data in the same environment, a ``.png``, a
``.pdf`` or a ``.svg`` is the same file, byte for byte. It does not hold from one environment to
another: each of these files names the version of matplotlib that wrote it, and its bytes also
follow the libraries matplotlib draws text and compresses with. Nor does it hold for PostScript
(``.ps``, ``.eps``) and compressed SVG (``.svgz``), which still carry the time: matplotlib has
no option that leaves it out of the first, and gzip stamps the second.
"""

from __future__ import annotations

import os
from pathlib import Path

# What the ids of an SVG are derived from, with the content they name, instead of a random salt.
SVG_HASH_SALT = "planktonzilla"

# The entry of ``metadata`` that holds the time of the call, by format; ``None`` leaves it out.
UNDATED = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}


def save_figure(figure, path: str | os.PathLike, **options) -> None:
    """``figure.savefig(path, **options)`` without the time of the call in the file.

    Args:
        figure: The matplotlib figure.
        path: Where to write it. The format is the one of ``format`` where it is given, else of
            the extension, else of the setting ``savefig.format``, as for ``savefig``.
        **options: Passed on to ``savefig`` (``dpi``, ``bbox_inches``, ...). An entry of
            ``metadata`` given here is kept, a date included.
    """
    import matplotlib

    # The format as matplotlib settles it: the one asked for, else the extension, else the setting.
    kind = str(options.get("format") or Path(path).suffix.lstrip(".") or matplotlib.rcParams["savefig.format"]).lower()
    if kind in UNDATED:
        options["metadata"] = {**UNDATED[kind], **(options.get("metadata") or {})}
    # The salt is set here, for the time of the call, and not by the caller beforehand: the figures
    # are drawn under ``style.context("default")``, which sets every parameter back to its default.
    with matplotlib.rc_context({"svg.hashsalt": SVG_HASH_SALT} if kind == "svg" else {}):
        figure.savefig(path, **options)
