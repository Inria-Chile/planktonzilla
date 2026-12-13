#!/usr/bin/env python
"""Make the copy of PlanktonSet-1 that the importer downloads, from NOAA's static FTP tree.

Why this exists
---------------
`planktonset1.0` is published two ways, and both are awkward:

- ``download_uris`` names NCEI's Archive Management System *download* endpoint, which
  does not serve a stored file — it tars the whole 0127422 accession on demand. Measured
  2026-08-27: ~22 s to first byte, ~0.6 MB/s (about an hour), ``Range`` IGNORED (a ranged
  GET answers 200, not 206), no ``Content-Length``, and a sustained ``503`` when busy —
  it was still 503 a day later, and on 2026-12-13 it timed out outright. An hour-long
  transfer that cannot resume and cannot be size-checked fails often and loses
  everything each time.
- NOAA also mirrors the same accession statically, but publishes no archive there — only
  the extracted tree. Fetching it is resumable and verifiable, but it is ~60k round trips.

The data itself, though, is 121 classes / 60,736 JPEGs / 103.7 MB, and has not changed
since 2015. Re-fetching an immutable 104 MB dataset from a fragile generator on every
fresh machine is the actual problem. So this script fetches the labeled tree ONCE,
verifies it, and packages it. That archive is kept on the Hugging Face Hub and pinned in
``configs/dataset_import/planktonset1.yaml`` (``archive_mirrors``: URL at a commit,
sha256, size), and the importer downloads it from there before it ever tries NCEI
(KNOWN_ISSUES.md, KI-30).

Making (or remaking) that copy::

    uv run python scripts/mirror_planktonset1.py --destination <dir>
    # ~4.3 h at 4 workers, resumable. If <dir> already holds the whole tree, skip FTP:
    uv run python scripts/mirror_planktonset1.py --destination <dir> --package-only

Either way it ends by printing the archive's size, sha256 and *tree digest*, and leaves an
upload folder (the archive plus a dataset card) with the ``hf upload`` command for it.

The tree digest is the sha256 of the sorted lines ``"<sha256 of file>  <class>/<file>"``,
one per image. It identifies the CONTENT — every image's bytes and label — whatever tar
and gzip made of it, so a copy rebuilt elsewhere can be compared with the published one
even when the two archives differ byte for byte. The importer computes it too, on every
route, and refuses a tree that does not match.

The archive itself is packaged deterministically — sorted entries, one fixed mtime, no
owner names, no gzip timestamp — so the same tree packs to the same bytes on any machine
whose zlib matches. Different zlib builds (zlib, zlib-ng) can still compress the same
input differently, which is why the tree digest, not the archive's sha256, is what ties a
rebuild to the published copy. Normalising the metadata also keeps the mirroring
machine's user name and clock out of a public file.

Without the Hub, the archive still works as a hand-downloaded file::

    uv run pz_import_dataset action=import dataset_import=planktonset1 \
      dataset_import.push_to_hub=false \
      dataset_import.manual_download_local_file_names=<abs path>/0127422.2.3.tar.gz

``action=import`` is not optional: the entry point defaults to ``action=show``, which only
queries the Hub and never imports anything. Inside a full ``pz_planktonzilla`` run the
same override goes through ``import_overrides``, where BOTH the list and the element need
quoting — the brackets are a glob to zsh, and Hydra's override grammar rejects a bare
``=`` inside a list element::

    uv run pz_planktonzilla repo_id=<org>/<name> "sources=[planktonset1.0]" base=local \
      'import_overrides=["dataset_import.manual_download_local_file_names=<abs path>.tar.gz"]'

Note that ``import_overrides`` is appended to EVERY selected source's block, so pass it
only when ``sources`` is this one source.

FTP rather than the HTTPS form of the same mirror on purpose: ``ncei.noaa.gov/robots.txt``
says ``Disallow: /data*``, which covers the HTTPS mirror path, while the FTP tree is the
bulk route the accession landing page itself advertises.

Resumable by construction: a file already on disk at its expected size is skipped, and
no FTP connection is opened while nothing is missing. Each file is written to a ``.part``
and renamed, so a file that exists is always complete.
"""

import argparse
import ftplib
import gzip
import hashlib
import io
import json
import os
import queue
import shutil
import sys
import tarfile
import threading
import time
from pathlib import Path

HOST = "ftp-oceans.ncei.noaa.gov"
ROOT = "/nodc/archive/arc0075/0127422/2.3/data/0-data/FINAL_Plankton_Segments_12082014"
SEGMENTS_DIRNAME = "FINAL_Plankton_Segments_12082014"
ARCHIVE_NAME = "0127422.2.3.tar.gz"
UPLOAD_DIRNAME = "hf_upload"
DEFAULT_HF_REPO = "project-oceania/planktonset1.0-source"

# Surveyed against the live mirror 2026-08-27. The run refuses to package anything that
# does not match these exactly, so a partial mirror can never be handed to the importer
# as if it were the whole source. PlanktonSet1DatasetImporter checks every import against
# the same three numbers; tests/test_planktonset1_importer.py pins the two sets equal.
EXPECTED_CLASSES = 121
EXPECTED_FILES = 60_736
EXPECTED_BYTES = 108_723_866

# Every archive entry gets this mtime: 2014-12-08, the date in the tree's own name.
ARCHIVE_MTIME = 1_417_996_800


def _check_name(name):
    """A name from the server's listing, refused unless it is one plain path segment.

    Listing names become local paths, and ``Path("/out") / "/etc/x"`` is ``/etc/x``: a
    name with a separator, or ``..``, would write outside the destination. NOAA would
    have to serve one for that to happen, but the check costs nothing.
    """
    if not name or name in (".", "..") or "/" in name or "\\" in name or "\x00" in name:
        raise ValueError(f"refusing an unsafe name from the FTP listing: {name!r}")
    return name


def _connect(retries=5):
    """One anonymous FTP session, retried — the host drops connections under load."""
    last = None
    for attempt in range(1, retries + 1):
        try:
            ftp = ftplib.FTP(HOST, timeout=120)
            ftp.login()
            ftp.set_pasv(True)
            return ftp
        except ftplib.all_errors as e:
            last = e
            time.sleep(min(30, 3 * attempt))
    raise RuntimeError(f"could not connect to {HOST} after {retries} attempts: {last}")


def _parse_list(lines):
    """``(dirs, {name: size})`` from the lines of one LIST reply.

    The size column here is the real byte count — unlike the HTTPS mirror's Apache index,
    which rounds to two significant figures and is therefore useless as a verification
    source. ``.`` and ``..`` are skipped, as a server listing them means nothing by it;
    any other name that is not one plain path segment stops the run.
    """
    dirs, files = [], {}
    for line in lines:
        parts = line.split(maxsplit=8)
        if len(parts) < 9 or parts[8] in (".", ".."):
            continue
        name = _check_name(parts[8])
        if line.startswith("d"):
            dirs.append(name)
        else:
            files[name] = int(parts[4])
    return dirs, files


def _listdir(ftp, path):
    """``(dirs, {name: size})`` for one remote directory.

    Parsed from LIST because this server rejects MLSD and refuses a path argument to
    LIST, so the session must CWD first.
    """
    ftp.cwd(path)
    lines = []
    ftp.retrlines("LIST", lines.append)
    return _parse_list(lines)


def _check_manifest(manifest):
    """Apply :func:`_check_name` to every name in a manifest, including a cached one.

    A ``.manifest.json`` written before names were checked is as much a listing from the
    server as a fresh one, so it is held to the same rule.
    """
    for klass, files in manifest.items():
        _check_name(klass)
        for name in files:
            _check_name(name)
    return manifest


def _survey(destination):
    """Build (or reuse) the per-class manifest of what the mirror holds."""
    cache = destination / ".manifest.json"
    if cache.exists():
        manifest = _check_manifest(json.loads(cache.read_text()))
        print(f"Reusing manifest for {len(manifest)} classes ({cache}).", flush=True)
        return manifest

    print("Surveying the mirror (one pass, ~2 min)…", flush=True)
    ftp = _connect()
    classes, _ = _listdir(ftp, ROOT)
    manifest = {}
    for i, klass in enumerate(classes, 1):
        _, files = _listdir(ftp, f"{ROOT}/{klass}")
        manifest[klass] = files
        if i % 20 == 0:
            print(f"  surveyed {i}/{len(classes)} classes", flush=True)
    ftp.quit()

    destination.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(manifest))
    return manifest


def _pending(manifest, out_root):
    """The ``(class, files)`` jobs with at least one file missing or short on disk."""
    jobs = []
    for klass, files in sorted(manifest.items()):
        for name, size in files.items():
            path = out_root / klass / name
            if not path.exists() or path.stat().st_size != size:
                jobs.append((klass, files))
                break
    return jobs


def _worker(jobs, out_root, counters, lock):
    """Drain per-class jobs over one long-lived connection, opened at the first fetch."""
    ftp = None
    while True:
        try:
            klass, files = jobs.get_nowait()
        except queue.Empty:
            break

        target_dir = out_root / klass
        target_dir.mkdir(parents=True, exist_ok=True)

        for name, size in files.items():
            destination = target_dir / name
            # Resume: a file already at its declared size is complete, so skip it.
            if destination.exists() and destination.stat().st_size == size:
                with lock:
                    counters["skipped"] += 1
                continue

            for attempt in range(1, 4):
                try:
                    if ftp is None:
                        ftp = _connect()
                    buffer = io.BytesIO()
                    ftp.cwd(f"{ROOT}/{klass}")
                    ftp.retrbinary(f"RETR {name}", buffer.write)
                    payload = buffer.getvalue()
                    if len(payload) != size:
                        raise OSError(f"got {len(payload)} bytes, expected {size}")

                    partial = target_dir / f".{name}.part"
                    partial.write_bytes(payload)
                    os.replace(partial, destination)
                    with lock:
                        counters["fetched"] += 1
                        counters["bytes"] += len(payload)
                    break
                except (*ftplib.all_errors, RuntimeError) as e:
                    if attempt == 3:
                        with lock:
                            counters["failed"] += 1
                            counters["failures"].append(f"{klass}/{name}: {e}")
                    else:
                        time.sleep(2 * attempt)
                        if ftp is not None:
                            try:
                                ftp.quit()
                            except Exception:
                                # The retry exists because this connection just failed;
                                # QUIT on a dead control channel raising too is expected,
                                # and the next attempt opens a new connection either way.
                                pass
                        ftp = None

        jobs.task_done()

    if ftp is not None:
        try:
            ftp.quit()
        except Exception:
            # Best-effort goodbye at teardown: a worker that just drained the queue may be
            # holding a connection the server already dropped, and nothing is left to do
            # with it either way.
            pass


def class_tree_files(root):
    """``[(relative path, path)]`` of the files a class-folder copy carries, sorted by path.

    The rule PlanktonSet1DatasetImporter applies: the non-dot folders directly under
    ``root`` are the classes, and every file inside them whose path has no dot-component
    is an image. So macOS's ``._*`` and ``.DS_Store``, and this script's own ``.part``
    files, are neither counted nor packaged.
    """
    files = []
    for klass in sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")):
        for path in klass.rglob("*"):
            relative = path.relative_to(root)
            if path.is_file() and not any(part.startswith(".") for part in relative.parts):
                files.append((relative.as_posix(), path))
    return sorted(files)


def _file_sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tree_digest(files):
    """sha256 over ``"<sha256>  <relative path>\\n"`` for each of ``files``, in path order.

    ``files`` is :func:`class_tree_files`' result. The same function, by the same rule,
    is ``dataset_importer.class_tree_digest``; a test pins the two equal.
    """
    digest = hashlib.sha256()
    for relative, path in sorted(files):
        digest.update(f"{_file_sha256(path)}  {relative}\n".encode("utf-8", "surrogateescape"))
    return digest.hexdigest()


def _inventory(out_root):
    """``(classes, files, bytes)`` of the tree at ``out_root``, counted as the importer counts."""
    files = class_tree_files(out_root)
    classes = {relative.split("/", 1)[0] for relative, _ in files}
    return len(classes), files, sum(path.stat().st_size for _, path in files)


def _normalised(info):
    """Tar metadata that depends on nothing but the tree: no owner, one mtime, plain modes."""
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = ARCHIVE_MTIME
    info.mode = 0o755 if info.isdir() else 0o644
    return info


def package(out_root, files, archive):
    """Write ``files`` (from :func:`class_tree_files`) to ``archive``, deterministically.

    The tree keeps its ``SEGMENTS_DIRNAME`` folder at the archive's root; the importer
    locates that folder wherever it sits, so no accession wrapper is needed. Entries are
    sorted, metadata normalised, and the gzip header carries no name and no timestamp.
    Written to a ``.part`` and renamed, so an archive that exists is complete.
    """
    tmp = archive.with_name(archive.name + ".part")
    with (
        open(tmp, "wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        tar.add(out_root, arcname=SEGMENTS_DIRNAME, recursive=False, filter=_normalised)
        for klass in sorted({relative.split("/", 1)[0] for relative, _ in files}):
            tar.add(out_root / klass, arcname=f"{SEGMENTS_DIRNAME}/{klass}", recursive=False, filter=_normalised)
        for relative, path in files:
            tar.add(path, arcname=f"{SEGMENTS_DIRNAME}/{relative}", recursive=False, filter=_normalised)
    os.replace(tmp, archive)
    return archive


DATASET_CARD = """---
license: other
pretty_name: "PlanktonSet 1.0 — labeled images of NCEI Accession 0127422 v2.3"
viewer: false
tags:
- plankton
- image-classification
size_categories:
- 10K<n<100K
---

# PlanktonSet 1.0 — labeled images of NCEI Accession 0127422 v2.3

An unchanged copy of the labeled image tree `{segments}` of NOAA NCEI Accession 0127422,
version 2.3 ("PlanktonSet 1.0", the 2015 National Data Science Bowl data): **{classes} class
folders, {files:,} JPEG images, {size_bytes:,} bytes**, packed into one archive.

| File | Bytes | sha256 |
| --- | --- | --- |
| `{archive}` | {archive_bytes:,} | `{archive_sha256}` |

**Tree digest** `{tree}` — the sha256 of the sorted lines `"<sha256 of image>  <class>/<image>"`,
one per image. It identifies the content, every image's bytes and label, independently of
how tar and gzip packed it.

## Why this copy exists

NCEI serves this accession through an on-demand generator that builds an archive of the whole
accession for every request, cannot resume an interrupted transfer, and is often slow or
unavailable. The labeled images have not changed since 2015, so the
[planktonzilla](https://github.com/Inria-Chile/planktonzilla) importer downloads this archive
from a pinned commit of this repository, checks its sha256 and size, and checks the extracted
tree against the counts and digest above. It falls back to NCEI only when this copy is
unavailable.

## Provenance

Fetched file by file from NOAA's static copy of the accession,
`ftp://{host}{root}`, by `scripts/mirror_planktonset1.py` in the planktonzilla repository.
Every file was checked against the size the server lists, and the whole tree against the
counts above, before packaging. Entries are sorted, with one fixed modification time
(2014-12-08, the date in the tree's name) and no owner names; the gzip header carries no
name or timestamp. Nothing else was changed: no image was added, removed, renamed or
re-encoded.

## License

planktonzilla records no license for this accession, so this copy is marked `other`, as the
project's other copies of it are. NCEI's record is the authority on its terms of use:
<https://doi.org/10.7289/v5d21vjd>.

## Citation

Cowen, R. K., Sponaugle, S., Robinson, K. L., Luo, J., & Guigand, C. (2015). PlanktonSet 1.0:
Plankton imagery data collected from F.G. Walton Smith in Straits of Florida from 2014-06-03 to
2014-06-06 and used in the 2015 National Data Science Bowl (NCEI Accession 0127422)
[PlanktonSet 1.0 (Version 2.3)]. NOAA National Centers for Environmental Information.
https://doi.org/10.7289/v5d21vjd

```bibtex
@dataset{{dataset:planktonset1.0,
  author    = {{Cowen, Robert K. and Sponaugle, Su and Robinson, Kelly L. and Luo, Jessica and Guigand, Cedric}},
  title     = {{PlanktonSet 1.0: Plankton imagery data collected from F.G. Walton Smith in Straits of Florida
               from 2014-06-03 to 2014-06-06 and used in the 2015 National Data Science Bowl (NCEI Accession 0127422)}},
  year      = {{2015}},
  publisher = {{NOAA National Centers for Environmental Information}},
  doi       = {{10.7289/v5d21vjd}},
  url       = {{https://doi.org/10.7289/v5d21vjd}}
}}
```
"""


def write_upload_folder(destination, archive, *, archive_sha256, tree, classes, files, size_bytes):
    """Lay out ``<destination>/hf_upload``: the archive and its dataset card, nothing else.

    A folder of its own so ``hf upload`` can take it whole: ``destination`` also holds the
    60,736-file tree and the manifest, which must not be uploaded. The archive is
    hard-linked in (copied where the filesystem refuses links), so it costs no space.
    """
    folder = destination / UPLOAD_DIRNAME
    folder.mkdir(parents=True, exist_ok=True)

    linked = folder / archive.name
    linked.unlink(missing_ok=True)
    try:
        os.link(archive, linked)
    except OSError:
        shutil.copy2(archive, linked)

    (folder / "README.md").write_text(
        DATASET_CARD.format(
            segments=SEGMENTS_DIRNAME,
            classes=classes,
            files=files,
            size_bytes=size_bytes,
            archive=archive.name,
            archive_bytes=archive.stat().st_size,
            archive_sha256=archive_sha256,
            tree=tree,
            host=HOST,
            root=ROOT,
        )
    )
    return folder


def _report(archive, folder, *, archive_sha256, tree, hf_repo):
    """Print what to pin and how to upload it."""
    size = archive.stat().st_size
    print(
        f"\nWrote {archive}\n"
        f"  size:        {size} bytes\n"
        f"  sha256:      {archive_sha256}\n"
        f"  tree digest: {tree}\n\n"
        f"Upload folder: {folder} (the archive and its dataset card).\n"
        f"Upload it to a PUBLIC, UNGATED dataset repo — the importer downloads it anonymously:\n"
        f"  uv run hf upload {hf_repo} {folder} . --repo-type dataset --no-private \\\n"
        f'    --commit-message "PlanktonSet 1.0 labeled tree (NCEI 0127422 v2.3), {size} bytes"\n\n'
        f"Then pin the COMMIT it made in configs/dataset_import/planktonset1.yaml:\n"
        f"  archive_mirrors:\n"
        f'    - url: "https://huggingface.co/datasets/{hf_repo}/resolve/<commit hash>/{archive.name}"\n'
        f'      sha256: "{archive_sha256}"\n'
        f"      size: {size}\n"
        f"and the tree digest as PlanktonSet1DatasetImporter.EXPECTED_TREE_SHA256.\n\n"
        f"Without the Hub, the archive also works as a hand-downloaded file:\n"
        f"  uv run pz_import_dataset action=import dataset_import=planktonset1 \\\n"
        f"    dataset_import.push_to_hub=false \\\n"
        f"    dataset_import.manual_download_local_file_names={archive}\n",
        flush=True,
    )


def _mirror(destination, out_root, workers):
    """Fetch whatever of the tree is missing. Returns False if any file failed."""
    manifest = _survey(destination)
    total_files = sum(len(files) for files in manifest.values())
    total_bytes = sum(sum(files.values()) for files in manifest.values())
    print(f"Mirror holds {len(manifest)} classes, {total_files} files, {total_bytes} bytes.", flush=True)

    pending = _pending(manifest, out_root)
    if not pending:
        print("Every file is already on disk at its listed size; nothing to fetch.", flush=True)
        return True

    jobs = queue.Queue()
    for job in pending:
        jobs.put(job)

    # Classes with nothing missing are never queued, so their files start out as skipped;
    # otherwise the progress line could never reach the total.
    queued = sum(len(files) for _, files in pending)
    counters = {"fetched": 0, "skipped": total_files - queued, "failed": 0, "bytes": 0, "failures": []}
    lock = threading.Lock()
    started = time.time()

    threads = [
        threading.Thread(target=_worker, args=(jobs, out_root, counters, lock), daemon=True) for _ in range(max(1, workers))
    ]
    for thread in threads:
        thread.start()

    while any(thread.is_alive() for thread in threads):
        time.sleep(30)
        with lock:
            done = counters["fetched"] + counters["skipped"]
        elapsed = time.time() - started
        rate = counters["fetched"] / elapsed if elapsed else 0
        remaining = (total_files - done) / rate / 60 if rate else float("inf")
        print(
            f"  {done}/{total_files} files ({counters['fetched']} fetched, {counters['skipped']} skipped, "
            f"{counters['failed']} failed) — {rate:.1f}/s, ~{remaining:.0f} min left",
            flush=True,
        )

    for thread in threads:
        thread.join()

    print(f"\nFetched for {(time.time() - started) / 60:.1f} min.", flush=True)
    if counters["failures"]:
        print(f"{len(counters['failures'])} failure(s); first few:", flush=True)
        for failure in counters["failures"][:5]:
            print(f"  {failure}", flush=True)
    return not counters["failures"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path("data/manual_downloads/planktonset1"),
        help="where the tree, the packaged archive and the upload folder are written",
    )
    # 4, not more: an investigator stalled this host for ~10 minutes with 6 concurrent
    # streams, and the failure mode was a silent hang rather than an error.
    parser.add_argument("--workers", type=int, default=4, help="concurrent FTP connections (keep <= 4)")
    parser.add_argument("--no-archive", action="store_true", help="mirror only; do not package a .tar.gz")
    parser.add_argument(
        "--package-only",
        action="store_true",
        help="do not touch the network: verify the tree already in --destination and package it",
    )
    parser.add_argument(
        "--hf-repo",
        default=DEFAULT_HF_REPO,
        help="the dataset repo named in the printed upload command (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    if args.package_only and args.no_archive:
        parser.error("--package-only and --no-archive together would do nothing")

    destination = args.destination.resolve()
    out_root = destination / SEGMENTS_DIRNAME

    if args.package_only:
        if not out_root.is_dir():
            print(f"No tree at {out_root}. Run without --package-only to fetch it first.", flush=True)
            return 1
    elif not _mirror(destination, out_root, args.workers):
        print("\nSome files failed. Re-run to fetch them (finished files are skipped).", flush=True)
        return 1

    classes, files, size_bytes = _inventory(out_root)
    print(f"On disk: {classes} classes, {len(files)} files, {size_bytes} bytes.", flush=True)

    # Refuse to package a partial mirror: an archive that LOOKS complete is exactly the
    # failure mode this whole exercise exists to remove.
    if (classes, len(files), size_bytes) != (EXPECTED_CLASSES, EXPECTED_FILES, EXPECTED_BYTES):
        print(
            f"\nINCOMPLETE — expected {EXPECTED_CLASSES} classes / {EXPECTED_FILES} files / "
            f"{EXPECTED_BYTES} bytes. Re-run without --package-only to fetch what is missing "
            f"(finished files are skipped).",
            flush=True,
        )
        return 1
    print("Matches the accession exactly.", flush=True)

    if args.no_archive:
        return 0

    archive = destination / ARCHIVE_NAME
    print(f"Packaging {archive}…", flush=True)
    package(out_root, files, archive)
    archive_sha256 = _file_sha256(archive)
    tree = tree_digest(files)
    folder = write_upload_folder(
        destination,
        archive,
        archive_sha256=archive_sha256,
        tree=tree,
        classes=classes,
        files=len(files),
        size_bytes=size_bytes,
    )
    _report(archive, folder, archive_sha256=archive_sha256, tree=tree, hf_repo=args.hf_repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
