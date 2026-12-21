"""Tests for scripts/mirror_planktonset1.py, which makes the copy the importer downloads.

The script's archive is pinned in configs/dataset_import/planktonset1.yaml and checked by
PlanktonSet1DatasetImporter on every import, so the two must agree on what the tree IS:
the same expected counts, the same rule for which files count, and the same tree digest.
These tests pin that agreement, the packaging's determinism, the --package-only promise
of no network, and the refusal of listing names that would write outside the destination
(CODE_REVIEW.md #15).
"""

import importlib.util
import tarfile

import pyrootutils
import pytest

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

import planktonzilla.dataset_import.dataset_importer as di

_spec = importlib.util.spec_from_file_location("mirror_planktonset1", root / "scripts" / "mirror_planktonset1.py")
mirror = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mirror)


def _tree(base, layout):
    """``base/FINAL_Plankton_Segments_12082014`` holding ``{class: {file: bytes}}``."""
    out_root = base / mirror.SEGMENTS_DIRNAME
    for klass, files in layout.items():
        (out_root / klass).mkdir(parents=True)
        for name, data in files.items():
            (out_root / klass / name).write_bytes(data)
    return out_root


_LAYOUT = {"amphipods": {"0.jpg": b"aa", "1.jpg": b"b"}, "copepod_calanoid": {"7.jpg": b"ccc"}}


def _expect_layout(monkeypatch):
    """Shrink the accession's expected shape to _LAYOUT's: 2 classes, 3 files, 6 bytes."""
    monkeypatch.setattr(mirror, "EXPECTED_CLASSES", 2)
    monkeypatch.setattr(mirror, "EXPECTED_FILES", 3)
    monkeypatch.setattr(mirror, "EXPECTED_BYTES", 6)


def _no_network(monkeypatch):
    def _refuse(*args, **kwargs):
        raise AssertionError("this path must not open an FTP connection")

    monkeypatch.setattr(mirror.ftplib, "FTP", _refuse)


def test_the_script_and_the_importer_agree_on_the_accession():
    """Two copies of three numbers: the script refuses to package, the importer to import."""
    importer = di.PlanktonSet1DatasetImporter
    assert (mirror.EXPECTED_CLASSES, mirror.EXPECTED_FILES, mirror.EXPECTED_BYTES) == (
        importer.EXPECTED_CLASSES,
        importer.EXPECTED_FILES,
        importer.EXPECTED_BYTES,
    )
    assert mirror.SEGMENTS_DIRNAME.startswith(importer.SEGMENTS_DIR_PREFIX)


def test_the_script_and_the_importer_compute_the_same_tree_digest(tmp_path):
    """Same files counted, same digest — junk included in the tree to prove it is excluded."""
    out_root = _tree(tmp_path, _LAYOUT)
    (out_root / ".DS_Store").write_bytes(b"junk")
    (out_root / "amphipods" / "._0.jpg").write_bytes(b"appledouble")
    (out_root / "amphipods" / ".1.jpg.part").write_bytes(b"interrupted")

    ours = mirror.class_tree_files(out_root)
    theirs = di.class_tree_files(out_root)
    assert [relative for relative, _ in ours] == [relative for relative, _ in theirs]
    assert [relative for relative, _ in ours] == ["amphipods/0.jpg", "amphipods/1.jpg", "copepod_calanoid/7.jpg"]
    assert mirror.tree_digest(ours) == di.class_tree_digest(theirs)


@pytest.mark.parametrize("name", ["../escape.jpg", "/etc/passwd", "a/b.jpg", "a\\b.jpg", "", "nul\x00.jpg"])
def test_a_listing_name_that_would_leave_the_destination_is_refused(name):
    """CODE_REVIEW.md #15: ``Path("/out") / "/etc/x"`` is ``/etc/x``."""
    with pytest.raises(ValueError, match="unsafe name"):
        mirror._check_name(name)


def test_list_parsing_skips_dot_entries_and_refuses_traversal():
    """``.`` and ``..`` are listing noise; a name with a separator is an attack or a bug."""
    lines = [
        "drwxr-xr-x   2 ftp ftp     4096 Jan 01  2015 .",
        "drwxr-xr-x   2 ftp ftp     4096 Jan 01  2015 ..",
        "drwxr-xr-x   2 ftp ftp     4096 Jan 01  2015 amphipods",
        "-rw-r--r--   1 ftp ftp     1234 Jan 01  2015 100224.jpg",
        "-rw-r--r--   1 ftp ftp       10 Jan 01  2015 name with spaces.jpg",
    ]
    assert mirror._parse_list(lines) == (["amphipods"], {"100224.jpg": 1234, "name with spaces.jpg": 10})

    with pytest.raises(ValueError, match="unsafe name"):
        mirror._parse_list(["-rw-r--r--   1 ftp ftp 10 Jan 01  2015 ../../.bashrc"])


def test_a_cached_manifest_is_held_to_the_same_rule(tmp_path):
    """A .manifest.json written before names were checked is still a listing from the server."""
    (tmp_path / ".manifest.json").write_text('{"amphipods": {"../../evil.jpg": 3}}')
    with pytest.raises(ValueError, match="unsafe name"):
        mirror._survey(tmp_path)


def test_nothing_missing_means_no_connection(tmp_path, monkeypatch, capsys):
    """Re-running a finished mirror must not need the FTP host at all."""
    out_root = _tree(tmp_path, _LAYOUT)
    manifest = {klass: {name: len(data) for name, data in files.items()} for klass, files in _LAYOUT.items()}
    monkeypatch.setattr(mirror, "_survey", lambda destination: manifest)
    _no_network(monkeypatch)

    assert mirror._pending(manifest, out_root) == []
    assert mirror._mirror(tmp_path, out_root, workers=4)
    assert "nothing to fetch" in capsys.readouterr().out

    (out_root / "amphipods" / "1.jpg").write_bytes(b"")  # now short
    assert mirror._pending(manifest, out_root) == [("amphipods", manifest["amphipods"])]


def test_packaging_is_deterministic_and_keeps_only_the_counted_files(tmp_path):
    """Same tree, same bytes — regardless of file times, creation order, owner or junk."""
    first = _tree(tmp_path / "a", _LAYOUT)
    second = _tree(tmp_path / "b", dict(reversed(list(_LAYOUT.items()))))
    (second / "amphipods" / "._0.jpg").write_bytes(b"appledouble")
    (second / ".DS_Store").write_bytes(b"junk")
    for path in second.rglob("*"):
        path.touch()  # other mtimes

    archive_a = mirror.package(first, mirror.class_tree_files(first), tmp_path / "a.tar.gz")
    archive_b = mirror.package(second, mirror.class_tree_files(second), tmp_path / "b.tar.gz")

    assert archive_a.read_bytes() == archive_b.read_bytes()
    assert archive_a.read_bytes()[4:8] == b"\x00\x00\x00\x00", "no gzip timestamp"
    with tarfile.open(archive_a) as tar:
        members = tar.getmembers()
    assert [m.name for m in members] == [
        "FINAL_Plankton_Segments_12082014",
        "FINAL_Plankton_Segments_12082014/amphipods",
        "FINAL_Plankton_Segments_12082014/copepod_calanoid",
        "FINAL_Plankton_Segments_12082014/amphipods/0.jpg",
        "FINAL_Plankton_Segments_12082014/amphipods/1.jpg",
        "FINAL_Plankton_Segments_12082014/copepod_calanoid/7.jpg",
    ]
    assert {(m.uid, m.gid, m.uname, m.gname, m.mtime) for m in members} == {(0, 0, "", "", mirror.ARCHIVE_MTIME)}


def test_the_packaged_archive_passes_the_importers_checks(tmp_path, monkeypatch):
    """What the script uploads is what the importer accepts: counts and digest, after extraction."""
    out_root = _tree(tmp_path / "mirror", _LAYOUT)
    files = mirror.class_tree_files(out_root)
    archive = mirror.package(out_root, files, tmp_path / "0127422.2.3.tar.gz")

    extracted = tmp_path / "extracted"
    with tarfile.open(archive) as tar:
        tar.extractall(extracted, filter="data")

    importer = di.PlanktonSet1DatasetImporter(data_dir=tmp_path / "data")
    monkeypatch.setattr(di.PlanktonSet1DatasetImporter, "EXPECTED_CLASSES", 2)
    monkeypatch.setattr(di.PlanktonSet1DatasetImporter, "EXPECTED_FILES", 3)
    monkeypatch.setattr(di.PlanktonSet1DatasetImporter, "EXPECTED_BYTES", 6)
    monkeypatch.setattr(di.PlanktonSet1DatasetImporter, "EXPECTED_TREE_SHA256", mirror.tree_digest(files))
    importer.extracted_dirs = str(extracted)
    importer._verify_class_tree(importer._segments_root())


def test_package_only_packages_without_the_network_and_says_how_to_back_it_up(tmp_path, monkeypatch, capsys):
    """The lm-obe step: a finished tree in, an archive and its identity out, no FTP.

    Publishing the archive is not the script's job (a public mirror is uploaded by hand,
    the Hub backup is filled by pz_backup_sources), so it writes nothing beside it:
    no card and no upload folder of its own. The backup is gated, so the advice must not
    offer it as the anonymous mirror ``archive_mirrors`` pins.
    """
    _tree(tmp_path, _LAYOUT)
    _expect_layout(monkeypatch)
    _no_network(monkeypatch)

    assert mirror.main(["--destination", str(tmp_path), "--package-only"]) == 0

    archive = tmp_path / mirror.ARCHIVE_NAME
    sha256 = di.file_sha256(archive)
    digest = mirror.tree_digest(mirror.class_tree_files(tmp_path / mirror.SEGMENTS_DIRNAME))
    assert sorted(path.name for path in tmp_path.iterdir() if not path.name.startswith(".")) == [
        mirror.ARCHIVE_NAME,
        mirror.SEGMENTS_DIRNAME,
    ]

    out = capsys.readouterr().out
    assert f"size:        {archive.stat().st_size} bytes" in out
    assert f"sha256:      {sha256}" in out
    assert f"tree digest: {digest}" in out
    assert f'extra_overrides: ["dataset_import.manual_download_local_file_names={archive}"]' in out
    # Named, and not as a step to take: that run would put this copy where builds read NCEI's own archive.
    assert "uv run pz_backup_sources 'sources=[planktonset1.0]'" in out
    assert "would put this copy in its place, recorded as made by hand" in out
    assert "A build never takes such a\n   copy from the backup" in out
    assert "hf upload" not in out
    assert "the gated Hub backup cannot be one" in out
    assert "archive_mirrors entry" not in out


def test_package_only_refuses_an_incomplete_tree(tmp_path, monkeypatch, capsys):
    """A short tree is never packaged: an archive that looks complete is the failure to avoid."""
    _tree(tmp_path, {"amphipods": {"0.jpg": b"aa"}})
    _expect_layout(monkeypatch)
    _no_network(monkeypatch)

    assert mirror.main(["--destination", str(tmp_path), "--package-only"]) == 1
    assert not (tmp_path / mirror.ARCHIVE_NAME).exists()
    assert "INCOMPLETE" in capsys.readouterr().out
    assert mirror.main(["--destination", str(tmp_path / "nowhere"), "--package-only"]) == 1
