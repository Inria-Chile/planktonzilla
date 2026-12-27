"""
(c) Inria

Tests of planktonzilla.paper.files: a file has its name when it is whole, and not before, and what
reads one that is not whole says which it is.
"""

from __future__ import annotations

import errno
import re

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from planktonzilla.paper import files
from planktonzilla.paper.files import is_hidden, not_whole, parquet_footer, read_json, whole_file, write_whole


def test_a_file_gets_its_name_when_the_block_ends(tmp_path):
    path = tmp_path / "train_mean.npy"
    with whole_file(path) as partial:
        assert partial.parent == path.parent, "a rename across file systems is a copy, which can stop half-way"
        partial.write_bytes(b"first half, ")
        assert not path.exists()
        with open(partial, "ab") as handle:
            handle.write(b"second half")
    assert path.read_bytes() == b"first half, second half"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("error", [OSError("No space left on device"), KeyboardInterrupt()], ids=["full disk", "interrupted"])
@pytest.mark.parametrize("before", [None, b"the file of an earlier run"], ids=["new", "replacing"])
def test_a_block_that_fails_leaves_what_was_there(tmp_path, before, error):
    path = tmp_path / "source.json"
    if before is not None:
        path.write_bytes(before)
    with pytest.raises(type(error)), whole_file(path) as partial:
        partial.write_bytes(b"a part")
        raise error
    assert [found.name for found in tmp_path.iterdir()] == ([] if before is None else ["source.json"])
    assert before is None or path.read_bytes() == before


def test_a_block_that_wrote_nothing_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError), whole_file(tmp_path / "nothing"):
        pass
    assert not list(tmp_path.iterdir())


def test_text_is_written_as_utf_8_and_replaces_the_file(tmp_path):
    write_whole(tmp_path / "card.md", "old\n")
    write_whole(str(tmp_path / "card.md"), "Bacillariophyceæ\n")
    assert (tmp_path / "card.md").read_bytes() == "Bacillariophyceæ\n".encode()
    assert [path.name for path in tmp_path.iterdir()] == ["card.md"]


@pytest.mark.parametrize(
    ("content", "said"),
    [
        (b'{"finished": tr', r"Expecting value: line 1 column 14"),
        (b"", r"Expecting value: line 1 column 1"),
        (b"PAR1\xff\xfe", r"'utf-8' codec can't decode byte 0xff"),
    ],
    ids=["cut", "empty", "another kind"],
)
def test_a_record_that_is_not_whole_is_named(tmp_path, content, said):
    """The parser says where it stopped, "Expecting value: line 1 column 1 (char 0)", and not in which file."""
    path = tmp_path / "embed.json"
    path.write_bytes(content)
    for missing_ok in (False, True):
        with pytest.raises(
            ValueError, match=rf"embed\.json is not a whole JSON file \({said}.*\): a copy that did not finish, or a "
        ):
            read_json(path, missing_ok=missing_ok)


def test_a_footer_that_is_there_and_damaged_is_named_as_one_that_is_cut_off(tmp_path):
    """pyarrow said "Couldn't deserialize thrift: TProtocolException: Invalid data", of one file among 189."""
    path = tmp_path / "train-00100-of-00189.parquet"
    pq.write_table(pa.table({"row_idx": range(1_000), "dataset": ["whoi"] * 1_000}), path)
    whole = path.read_bytes()
    assert parquet_footer(path).num_rows == 1_000
    footer = len(whole) - 8 - int.from_bytes(whole[-8:-4], "little")
    for damaged in (whole[:footer] + bytes(60) + whole[footer + 60 :], whole[:-1], whole[: len(whole) // 2], b""):
        path.write_bytes(damaged)
        with pytest.raises(
            ValueError, match=rf"^{re.escape(str(path))} is not a whole Parquet file \(\S.+\): a copy that did "
        ):
            parquet_footer(path)
    # What the system says of a file is not taken for damage.
    with pytest.raises(FileNotFoundError, match=r"absent\.parquet"):
        parquet_footer(tmp_path / "absent.parquet")


@pytest.mark.parametrize("number", [errno.EIO, errno.ESTALE, errno.EACCES])
def test_a_footer_that_the_system_does_not_read_is_named(tmp_path, monkeypatch, number):
    """A disk that fails, a network file system: pyarrow says "Error reading bytes from file", and not from which."""

    def refuse(path):
        raise OSError(number, "Error reading bytes from file. Detail: [errno]")

    monkeypatch.setattr(files.pq, "read_metadata", refuse)
    with pytest.raises(OSError, match=r"train-00100-of-00189\.parquet") as refused:
        parquet_footer(tmp_path / "train-00100-of-00189.parquet")
    assert refused.value.errno == number
    assert isinstance(refused.value, PermissionError) == (number == errno.EACCES)
    assert "Error reading bytes" in str(refused.value.__cause__)


@pytest.mark.parametrize(
    ("cause", "said"),
    [
        (None, "file: a copy"),
        (EOFError(), "file (EOFError()): a copy"),
        (
            ValueError("The header is large.\nTo allow loading, adjust `max_header_size`.\n"),
            "file (The header is large.): a copy",
        ),
    ],
    ids=["none", "without a text", "of several lines"],
)
def test_what_was_said_of_a_file_is_repeated_in_one_line(cause, said):
    assert str(not_whole("a.npz", ".npz", cause)).startswith(f"a.npz is not a whole .npz {said} that did not finish")


def test_a_hidden_file_is_known_by_its_own_name():
    assert is_hidden("data/test/._part-00000.parquet") and is_hidden(".DS_Store")
    assert not is_hidden(".cache/data/part-00000.parquet")  # the directory may be anywhere


def test_a_record_is_read_as_it_was_written(tmp_path):
    write_whole(tmp_path / "labels.json", '["æ", null, 1.5]')
    assert read_json(str(tmp_path / "labels.json")) == ["æ", None, 1.5]
    assert read_json(tmp_path / "absent.json", missing_ok=True) is None
    with pytest.raises(FileNotFoundError, match=r"absent\.json"):
        read_json(tmp_path / "absent.json")
