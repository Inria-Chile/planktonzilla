"""
(c) Inria

How a file that a later run relies on is written, and what is said of one that is not whole.

The long steps of the reproduction (``pz_paper metadata``, ``materialize``, ``embed``) are run again
to continue one that stopped, and do not make again what is already there. A file that has its name
must therefore be a whole one. Written under its name from the first byte, it would be taken for
finished after a full disk or an interruption had left a part of it.

The steps can also run on different machines, with the files copied between them. A copy that
stopped leaves a part under the whole name, and what a parser says of it, "Expecting value: line 1
column 1", does not say in which of hundreds of files: the readers here name it.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


@contextlib.contextmanager
def whole_file(path: str | os.PathLike) -> Iterator[Path]:
    """Where to write ``path``: a name beside it, which becomes ``path`` when the block ends.

    When the block fails, what it wrote is removed and ``path`` is as it was before.
    """
    path = Path(path)
    partial = path.with_name(path.name + ".part")
    try:
        yield partial
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def write_whole(path: str | os.PathLike, text: str) -> None:
    """Write a small text file: it is whole, or it is as it was."""
    with whole_file(path) as partial:
        partial.write_text(text, encoding="utf-8")


def not_whole(path: str | os.PathLike, kind: str, cause: Exception | None = None) -> ValueError:
    """The error to raise for a file that is there and cannot be read as a ``kind`` file; ``cause`` is what was said of it.

    The first line of it is repeated: what follows in some is advice for another caller. One
    without a text is named by its kind.
    """
    said = "" if cause is None else f" ({(str(cause).strip() or repr(cause)).splitlines()[0]})"
    return ValueError(f"{path} is not a whole {kind} file{said}: a copy that did not finish, or a file of another kind.")


def read_json(path: str | os.PathLike, *, missing_ok: bool = False) -> Any:
    """The content of a JSON file.

    Args:
        path: The file.
        missing_ok: Return ``None`` when it does not exist.

    Raises:
        ValueError: It is not whole (:func:`not_whole`).
    """
    path = Path(path)
    if missing_ok and not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:  # of the parser, or of bytes that are no text
        raise not_whole(path, "JSON", error) from error


def is_hidden(path: str | os.PathLike) -> bool:
    """Whether the name starts with a dot, which ``datasets`` takes for no file of a dataset.

    macOS can leave such a file, ``._part-00000.parquet``, beside one it copies to a disk of
    another kind or puts in an archive: it holds attributes of that file, and no rows.
    """
    return Path(path).name.startswith(".")


def parquet_footer(path: str | os.PathLike) -> pq.FileMetaData:
    """The footer of a Parquet file of this machine: its columns and its rows, without reading them.

    Raises:
        ValueError: It is not whole (:func:`not_whole`): the footer is the end of the file.
        OSError: The system refused it: there is no such file, it may not be read, or the disk failed.
    """
    try:
        return pq.read_metadata(path)
    except (pa.ArrowInvalid, OSError) as error:
        # pyarrow's for a footer that is there and damaged is an OSError too, and one without a number. Of a
        # read that failed it says why, and not of which file.
        number = getattr(error, "errno", None)
        if number is not None:
            raise OSError(number, os.strerror(number), str(path)) from error
        raise not_whole(path, "Parquet", error) from error
