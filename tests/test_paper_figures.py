"""
(c) Inria

Tests of planktonzilla.paper.figures: a figure written twice is the same file.

matplotlib takes the time it writes into a PDF or an SVG from the variable SOURCE_DATE_EPOCH
where it is set, and from the clock otherwise. The tests set the variable to two different
values to stand for two runs at two different times: a file that held the time of the call
would then differ every time, and not only when two writes straddle a second.
"""

from __future__ import annotations

import ast
import datetime
import re
from pathlib import Path

import matplotlib
import pytest
from matplotlib import style
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PIL import Image

from planktonzilla.paper import figures
from planktonzilla.paper.figures import save_figure

# Two moments a run could have been made at, in seconds since 1970, as matplotlib reads them.
MOMENTS = ("86400", "1700000000")


def picture() -> Figure:
    """A figure with what the figures of the paper have: text, a legend, a layer of pixels and a clipped shape."""
    with style.context("default"):
        figure = Figure(figsize=(3.0, 2.0))
        axis = figure.subplots()
        axis.plot([0, 1, 2], [0, 1, 4], label="a line")
        axis.scatter([0, 1, 2], [4, 1, 0], rasterized=True, label="pixels")
        axis.add_patch(Circle((2.0, 4.0), 1.0, facecolor="#d3d3d3"))  # cut by the frame: a clip path
        axis.set_title("Shannon Diversity ($H'$)")
        axis.legend()
    return figure


def written_twice(tmp_path, monkeypatch, name: str, **options) -> list[Path]:
    """The picture drawn and saved at each of the two moments, under the same name in two directories."""
    paths = []
    for moment in MOMENTS:
        monkeypatch.setenv("SOURCE_DATE_EPOCH", moment)
        paths.append(tmp_path / moment / name)
        paths[-1].parent.mkdir()
        save_figure(picture(), paths[-1], **options)
    return paths


@pytest.mark.parametrize("suffix", [".png", ".pdf", ".svg"])
def test_a_figure_drawn_and_saved_at_two_different_times_is_the_same_file(tmp_path, monkeypatch, suffix):
    """What the figure modules promise of a rerun, for the three formats it holds for."""
    first, second = written_twice(tmp_path, monkeypatch, f"figure{suffix}", dpi=50)
    assert first.stat().st_size > 0
    assert first.read_bytes() == second.read_bytes()


def test_plain_savefig_is_what_puts_the_time_in_a_vector_file(tmp_path, monkeypatch):
    """The reason the module exists, on the matplotlib installed: without it the two vector formats differ."""
    for suffix in (".pdf", ".svg"):
        files = []
        for moment in MOMENTS:
            monkeypatch.setenv("SOURCE_DATE_EPOCH", moment)
            path = tmp_path / f"{moment}{suffix}"
            picture().savefig(path, dpi=50)
            files.append(path.read_bytes())
        assert files[0] != files[1], suffix


def test_a_pdf_and_an_svg_hold_no_date_and_every_format_names_its_matplotlib(tmp_path, monkeypatch):
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)  # the clock, as in a run
    for suffix in (".png", ".pdf", ".svg"):
        save_figure(picture(), tmp_path / f"figure{suffix}", dpi=50)
    pdf = (tmp_path / "figure.pdf").read_bytes()
    assert b"CreationDate" not in pdf and b"ModDate" not in pdf
    svg = (tmp_path / "figure.svg").read_text(encoding="utf-8")
    assert "<dc:date>" not in svg
    # The version is in all three, which is why a file is the same only under one matplotlib.
    version = matplotlib.__version__
    assert f"/Creator (Matplotlib v{version}".encode() in pdf
    assert f"Matplotlib v{version}" in svg
    assert version in Image.open(tmp_path / "figure.png").info["Software"]


def test_the_ids_of_an_svg_do_not_change_from_one_call_to_the_next(tmp_path, monkeypatch):
    """Without a fixed salt matplotlib names clip paths, markers and embedded images after a random number."""
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    first, second = tmp_path / "first.svg", tmp_path / "second.svg"
    save_figure(picture(), first)
    save_figure(picture(), second)
    ids = re.findall(r'\bid="([^"]+)"', first.read_text(encoding="utf-8"))
    assert len(ids) > 10 and any(name.startswith("p") for name in ids)  # glyphs, markers and the clip path
    assert ids == re.findall(r'\bid="([^"]+)"', second.read_text(encoding="utf-8"))
    assert first.read_bytes() == second.read_bytes()


def test_the_salt_is_set_for_the_call_under_a_style_that_resets_it_and_is_not_left_behind(tmp_path):
    """The figures are saved under ``style.context("default")``, which puts every parameter back to its default."""
    files = []
    with matplotlib.rc_context({"svg.hashsalt": "the caller's"}):
        with style.context("default"):
            assert matplotlib.rcParams["svg.hashsalt"] is None  # what a salt set beforehand would have become
            for name in ("first.svg", "second.svg"):
                save_figure(picture(), tmp_path / name)
                files.append((tmp_path / name).read_bytes())
            assert matplotlib.rcParams["svg.hashsalt"] is None
        assert matplotlib.rcParams["svg.hashsalt"] == "the caller's"
    assert files[0] == files[1]
    # Another format does not touch the parameter either.
    with matplotlib.rc_context({"svg.hashsalt": "the caller's"}):
        save_figure(picture(), tmp_path / "figure.pdf")
        assert matplotlib.rcParams["svg.hashsalt"] == "the caller's"


def test_the_options_of_savefig_are_passed_on(tmp_path):
    save_figure(picture(), tmp_path / "small.png", dpi=50)
    save_figure(picture(), tmp_path / "large.png", dpi=100)
    save_figure(picture(), tmp_path / "tight.png", dpi=100, bbox_inches="tight", pad_inches=0.0)
    assert Image.open(tmp_path / "small.png").size == (150, 100)
    assert Image.open(tmp_path / "large.png").size == (300, 200)
    tight = Image.open(tmp_path / "tight.png").size
    assert tight[0] < 300 and tight[1] < 200  # the white around the axes is cut off


def test_the_format_is_the_one_asked_for_or_the_one_of_the_extension_whatever_its_case(tmp_path, monkeypatch):
    for moment in MOMENTS:
        monkeypatch.setenv("SOURCE_DATE_EPOCH", moment)
        save_figure(picture(), tmp_path / f"{moment}.PDF")
        save_figure(picture(), tmp_path / f"{moment}.out", format="svg")
        save_figure(picture(), tmp_path / f"{moment}.figure", format="PDF")
    first, second = MOMENTS
    for name in ("{}.PDF", "{}.out", "{}.figure"):
        assert (tmp_path / name.format(first)).read_bytes() == (tmp_path / name.format(second)).read_bytes(), name
    assert (tmp_path / f"{first}.PDF").read_bytes().startswith(b"%PDF")
    assert (tmp_path / f"{first}.figure").read_bytes().startswith(b"%PDF")
    assert b"<svg" in (tmp_path / f"{first}.out").read_bytes()


def test_a_path_without_an_extension_is_treated_as_the_format_matplotlib_then_writes(tmp_path, monkeypatch):
    """Without an extension matplotlib writes the format of ``savefig.format`` and adds its extension to the name."""
    with matplotlib.rc_context({"savefig.format": "svg"}):
        first, second = written_twice(tmp_path, monkeypatch, "figure")
    assert not first.exists()
    files = [path.with_name("figure.svg").read_bytes() for path in (first, second)]
    assert b"<svg" in files[0] and b"<dc:date>" not in files[0]
    assert files[0] == files[1]
    (tmp_path / "pdf").mkdir()
    with matplotlib.rc_context({"savefig.format": "pdf"}):
        first, second = written_twice(tmp_path / "pdf", monkeypatch, "figure")
    assert first.with_name("figure.pdf").read_bytes() == second.with_name("figure.pdf").read_bytes()


def test_metadata_given_by_the_caller_is_kept_a_date_included(tmp_path):
    save_figure(picture(), tmp_path / "titled.pdf", metadata={"Title": "Figure 2"})
    titled = (tmp_path / "titled.pdf").read_bytes()
    assert b"/Title (Figure 2)" in titled and b"CreationDate" not in titled
    save_figure(picture(), tmp_path / "dated.pdf", metadata={"CreationDate": datetime.datetime(2026, 5, 22)})
    assert b"/CreationDate (D:20260522" in (tmp_path / "dated.pdf").read_bytes()
    save_figure(picture(), tmp_path / "titled.svg", metadata={"Title": "Figure 2"})
    svg = (tmp_path / "titled.svg").read_text(encoding="utf-8")
    assert "<dc:title>Figure 2</dc:title>" in svg and "<dc:date>" not in svg
    save_figure(picture(), tmp_path / "dated.svg", metadata={"Date": "2026-05-22"})
    assert "<dc:date>2026-05-22</dc:date>" in (tmp_path / "dated.svg").read_text(encoding="utf-8")


def test_the_module_is_imported_without_matplotlib():
    """The figure modules import it at their top and must load where the development group is not installed."""
    tree = ast.parse(Path(figures.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported == {"__future__", "os", "pathlib"}
