"""
(c) Inria

Download, normalize, and push public plankton source datasets to HuggingFace Hub.

Defines the :class:`DatasetImporter` abstract base class and one concrete
subclass per source dataset (ZooLake, ZooScanNet, WHOI, EcoTaxa-derived sets,
etc.). The shared lifecycle is: download + extract the raw archive, normalize it
into a torchvision-style imagefolder layout (the per-source ``_prepare_imagefolder``
hook), load it as a HuggingFace ``imagefolder`` dataset, and — when gated on by
``push_to_hub`` — push the dataset and a rendered dataset card to the Hub.

This module also holds the dataset-card Jinja template and small image/zip/IO
helpers used during normalization.
"""

import concurrent.futures
import csv
import glob
import gzip
import hashlib
import importlib.metadata
import math
import os
import re
import shutil
import stat
import time
import zlib
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from multiprocessing import cpu_count
from pathlib import Path
from shutil import copy2, copytree, move, rmtree
from typing import ClassVar, Dict, Final, Optional, Union
from urllib.parse import urlsplit
from zipfile import ZipFile, is_zipfile

import aiohttp
import numpy as np
import plotext as plt
import requests
from datasets import (
    Dataset,
    DatasetDict,
    load_dataset,
    load_dataset_builder,
)
from datasets.download import DownloadConfig, DownloadManager
from datasets.utils.file_utils import hash_url_to_filename
from huggingface_hub import DatasetCard
from humanize import naturaldelta, naturalsize
from PIL import Image
from rich import print as rich_print
from rich.markdown import Markdown
from tqdm import tqdm

import planktonzilla.dataset_import.public_data as public_data
from planktonzilla.dataset import compute_mean_and_std_dev
from planktonzilla.dataset_import import source_backup
from planktonzilla.dataset_import.metadata import MetadataExtractor
from planktonzilla.dataset_import.metadata_sources.ecotaxa import (
    FlowCamEcoTaxaMetadata,
    ISIISEcoTaxaMetadata,
    PlanktoScopeEcoTaxaMetadata,
    UVP6EcoTaxaMetadata,
    ZooCAMPelgasMetadata,
    ZooScanEcoTaxaMetadata,
)
from planktonzilla.dataset_import.metadata_sources.files import (
    GlobalUVP5Metadata,
    MedPlanktonSetMetadata,
    PlanktonSet1Metadata,
    ZooLakeMetadata,
)
from planktonzilla.dataset_import.metadata_sources.live import WHOI_HDR_ARCHIVE, JEDIOceansMetadata, WHOIMetadata
from planktonzilla.utils.logger import get_pylogger

logger = get_pylogger(__name__)

DATACARD_TEMPLATE = """
---
# For reference on dataset card metadata, see the spec: https://github.com/huggingface/hub-docs/blob/main/datasetcard.md?plain=1
# Doc / guide: https://huggingface.co/docs/hub/datasets-cards
{{ card_data }}
---
# Dataset *{{ pretty_name | default("Dataset Name", true) }}*
{{ dataset_description | default("[More Information Needed]", true) }}

- **Original dataset available online at:**  <{{ source_url | default("[More Information Needed]", true)}}>.
- **Original dataset license:** <{{ license | default("[More Information Needed]", true)}}>.

## Details

- **train split means (RGB):** {{ dataset_means | default("[More Information Needed]", true) }}
- **train split standard deviations (RGB):** {{ dataset_stds | default("[More Information Needed]", true) }}

{{ report_markdown | default("[More Information Needed]", true) }}

## Reference
{{ citation_apa | default("[More Information Needed]", true)}}

### BibTEX
```bibtex
{{ citation_bibtex | default("[More Information Needed]", true)}}
```

## Usage
```python
from datasets import load_dataset

dataset = load_dataset("{{hf_org_name}}/{{hf_dataset_name}}")
```
"""


@lru_cache(maxsize=1)
def default_user_agent() -> str:
    """How this project identifies itself to the archives it downloads from.

    Identification, not impersonation: the string names the project, its version and its
    repository, so an archive maintainer seeing it in a log can tell who is fetching and
    where to complain. Nothing here pretends to be a browser.

    It exists because leaving it unset is not neutral — it means sending whatever the
    underlying library sends, and that is what gets refused. Measured against
    darchive.mblwhoilibrary.org (whoi's host) on 2026-08-04, one one-byte ranged GET per
    User-Agent:

        python-requests/2.34.2      -> connection dropped
        datasets/5.0.0; python/…    -> connection dropped
        aiohttp default / no UA     -> connection dropped
        Chrome 140                  -> connection dropped
        curl/8.7.1                  -> 206, application/zip, 1,158,978,503 bytes
        planktonzilla/<v> (+repo)   -> 206, application/zip

    So the host blocks known library User-Agents (and, oddly, a browser one) rather than
    automated access as such: identifying honestly is enough, and all nine whoi archives
    are reachable again.
    """
    try:
        version = importlib.metadata.version("planktonzilla")
    except importlib.metadata.PackageNotFoundError:
        # Running from a source tree that was never installed. The version is decoration
        # in this string; the identity and the contact URL are the parts that matter.
        version = "unknown"
    return f"planktonzilla/{version} (+https://github.com/Inria-Chile/planktonzilla)"


def is_dir_empty(dir: Path) -> bool:
    """Return True if ``dir`` is None, missing, or contains no entries."""
    if dir and dir.exists() and os.listdir(dir):
        return False
    return True


def strip_ansi_codes(text):
    """
    Removes ANSI escape sequences from a string.
    """
    reaesc = re.compile(r"\x1b[^m]*m")
    return reaesc.sub("", text)


def copytree_filtered(src: Path, dst: Path):
    """Copy a directory tree into ``dst``, skipping macOS junk (``._*``, ``.DS_Store``).

    Merges into ``dst`` if it already exists (``dirs_exist_ok=True``).
    """
    copytree(
        src,
        dst,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("._*", ".DS_Store"),
    )


def report_dataset_content(huggingface_dataset: Dataset | DatasetDict) -> str:
    """Build a Markdown report of per-class sample counts for each split.

    Renders an ANSI-free ``plotext`` bar chart of the label histogram per split,
    suitable for embedding in the dataset card. Accepts a single ``Dataset`` or a
    ``DatasetDict`` (one section per split).

    Returns:
        The Markdown report string.
    """

    def report_split(dataset: Dataset, split_name: str | None = None) -> str:
        class_idxs, class_counts = np.unique(dataset["label"], return_counts=True)

        content = []
        for class_idx in class_idxs:
            class_name = dataset.features["label"].int2str(int(class_idx))
            content += [f"{class_idx}: {class_name}"]

        # A bare Dataset has no split to name; only the DatasetDict branch passes one.
        title = f"Label histogram for {split_name} split " if split_name else "Label histogram "
        plt.simple_bar(content, class_counts.astype(int), title=title, width=83)
        plt.show()

        return strip_ansi_codes(plt.build())

    if isinstance(huggingface_dataset, DatasetDict):
        split_reports = []
        split_reports = [
            f"**Samples per class for split `{split}`**\n ```{report_split(huggingface_dataset[split], split)}```\n"
            for split in huggingface_dataset
        ]
        return "\n".join(split_reports)
    else:
        return report_split(huggingface_dataset) + "\n"


def unzip(zip_file: Path, output_dir: Path, show_progress: bool = True):
    """Unzips a zip file showing progress.

    Args:
        zip_file (Path): file to unzip
        output_dir (Path): where to put results
    """
    with ZipFile(zip_file, "r") as zip_ref:
        for file in tqdm(
            iterable=zip_ref.namelist(),
            total=len(zip_ref.namelist()),
            desc=f"Extracting {zip_file.name} ({naturalsize(os.stat(zip_file).st_size)})",
            leave=False,
            disable=not show_progress,
        ):
            zip_ref.extract(member=file, path=output_dir)


def cleanup_imagefolder_empty_dirs(imagefolder_dir: Path) -> None:
    """Delete empty subfolders as torchvision ImageFolder crashes if a folder is empty."""
    for class_dir in os.listdir(imagefolder_dir):
        dir = imagefolder_dir / class_dir
        if dir.is_dir() and not os.listdir(dir):
            shutil.rmtree(dir)


# Suffixes treated as images when locating class folders. Suffix-only on purpose:
# find_class_root walks the whole extracted tree, so opening every candidate with PIL
# (as is_valid_image_file does) would be far too slow. Readability is checked later,
# behind check_image_file_integrity.
IMAGE_SUFFIXES: Final = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".ppm", ".webp"})

# Depth cap for find_class_root, counted from the extraction root. Every bundled source
# nests its class folders at most 4 levels down — the deepest measured is SYKE ZooScan
# 2024 at 3 ("SYKE-plankton_ZooScan_2024/images/SYKE-plankton_ZooScan_2024/<class>",
# after its nested zip is unwrapped) — so 6 leaves headroom without letting a
# pathological tree turn the scan into a full-disk walk.
MAX_CLASS_ROOT_DEPTH: Final = 6


def _subdirectories(dir: Path) -> list[Path]:
    """Immediate subdirectories of ``dir``, sorted, skipping dot-directories."""
    return sorted(p for p in dir.iterdir() if p.is_dir() and not p.name.startswith("."))


def _holds_images(dir: Path) -> bool:
    """Return True if ``dir`` directly contains at least one image file."""
    return any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in dir.iterdir())


def find_class_root(extraction_root: Path) -> Path:
    """Locate the directory whose immediate subdirectories are the class folders.

    Most importers hard-code the path from the extraction root down to the class
    folders (e.g. ``ZooScanNet/imgs``), which means a re-release that adds or renames
    a wrapper directory breaks them. This finds it instead: it scans the tree and
    returns the directory with the most immediate subdirectories that directly hold
    images, which is what a torchvision-style ``<class>/<image>`` layout looks like.

    Use it when the archive's internal layout is not pinned by a checksum, so a
    wrapper folder appearing or disappearing upstream is not a silent breakage.

    Args:
        extraction_root: Directory the archive was extracted into.

    Returns:
        The directory holding the class folders (may be ``extraction_root`` itself).

    Raises:
        RuntimeError: If no directory in the tree has an image-bearing subdirectory.
    """
    best_dir, best_count = None, 0

    queue = [(extraction_root, 0)]
    while queue:
        dir, depth = queue.pop(0)
        subdirs = _subdirectories(dir)

        # Ties keep the shallowest candidate: BFS reaches it first and the comparison
        # is strict, so a nested duplicate of the same layout cannot displace it.
        count = sum(1 for sub in subdirs if _holds_images(sub))
        if count > best_count:
            best_dir, best_count = dir, count

        if depth < MAX_CLASS_ROOT_DEPTH:
            queue.extend((sub, depth + 1) for sub in subdirs)

    if best_dir is None:
        raise RuntimeError(
            f"No class folders found under {extraction_root}: no directory within "
            f"{MAX_CLASS_ROOT_DEPTH} levels has a subdirectory containing images "
            f"({', '.join(sorted(IMAGE_SUFFIXES))})."
        )

    logger.info(f"Located {best_count} class folders under {best_dir}.")
    return best_dir


# Class-folder depths the no-explicit-splits fallback will try, shallowest first.
# 1 is the flat `<class>/<image>` layout every URL-based importer produces; 2 is the
# split `<split>/<class>/<image>` layout LenslessDatasetImporter (train/ + test/) and
# ZooLakeDatasetImporter (train_split/ + val_split/ + test_split/) produce.
IMAGEFOLDER_CLASS_DEPTHS: Final = (1, 2)


def resolve_imagefolder_glob(imagefolder_dir: Path) -> str:
    """Return a fixed-depth glob that resolves to the image FILES under ``imagefolder_dir``.

    The fallback used when no canonical ``train``/``validation``/``test`` directory is
    found. It was a single hard-coded depth-2 glob (``*/*[!._]*``), which matches only
    the flat ``<class>/<image>`` layout. On a split layout that pattern matches the class
    **directories** instead of files; ``datasets`` keeps only ``type == "file"``, so zero
    files resolved and the load died with ``Instruction "train" corresponds to no data!``.
    That made ``lensless`` and ``zoolake`` — both active registry entries — unbuildable.

    Why a depth LADDER and not a recursive ``**`` glob: ``imagefolder`` infers the label
    from each file's parent directory and only emits a ``label`` column when the matched
    files sit at a uniform depth. A recursive glob also picks up any stray image sitting
    at the imagefolder root, which breaks that uniformity — the loader then silently drops
    ``label`` entirely and ``_taxonomy_row``'s ``class_names[example["label"]]`` raises.
    A fixed depth keeps the layout uniform and keeps root-level strays out.

    Depth 1 is tried first, so every flat source resolves exactly the pattern it always
    did. Only a layout that yields no files at depth 1 — i.e. one that raises today —
    falls through to depth 2. ``original_path`` is unaffected either way: the caller's
    single-split fallback keeps ``n_splits == 1``, so it stays the last two path chunks.

    When NO depth yields a file the shallowest pattern is returned anyway — deliberately,
    to keep this function output-preserving. That is the string the caller has always
    passed to ``load_dataset``, so an empty or unreadable imagefolder still fails exactly
    where and how it did before, rather than acquiring a new failure mode here. Raising
    instead would also break every caller that never resolves the pattern against a real
    filesystem, which is what the ``load_dataset``-monkeypatching Hydra tests do.

    Args:
        imagefolder_dir: Root of the imagefolder to probe.

    Returns:
        A glob string suitable for ``load_dataset("imagefolder", data_files=...)``.
    """
    patterns = [str(imagefolder_dir.joinpath(*["*"] * depth, "[!._]*")) for depth in IMAGEFOLDER_CLASS_DEPTHS]

    for depth, pattern in zip(IMAGEFOLDER_CLASS_DEPTHS, patterns):
        if any(Path(match).is_file() for match in glob.glob(pattern)):
            if depth != 1:
                logger.info(f"Imagefolder {imagefolder_dir} nests classes {depth} levels deep; using {pattern}.")
            return pattern

    logger.warning(
        f"No image files found under {imagefolder_dir} at any tried depth ({', '.join(patterns)}). "
        f"Falling back to {patterns[0]}; the loader will report the empty result. The imagefolder "
        f"is empty, or its class folders are nested deeper than {max(IMAGEFOLDER_CLASS_DEPTHS)} "
        f"levels — extend IMAGEFOLDER_CLASS_DEPTHS if so."
    )
    return patterns[0]


class FairdataResolutionError(RuntimeError):
    """The Fairdata Download API did not yield a usable download URL.

    Always carries the manual fallback, because that is what the caller has to do next.
    """


# Where Etsin, Fairdata's dataset portal, serves the Download API. It moved here from
# /api/download, which by 2026-12-13 answered 404 to every path (403 to requests' default
# User-Agent) — the failure that stopped the sykezooscan2024 and daplankton pre-flights.
# The importers' `fairdata_api_base` defaults to this same constant, so the two cannot drift.
FAIRDATA_API_BASE: Final = "https://etsin.fairdata.fi/api/v3/download"

# The proof-of-work algorithms Etsin's own client will solve (it refuses any other), and
# so the only ones a challenge can legitimately name.
FAIRDATA_CHALLENGE_ALGORITHMS: Final = ("PBKDF2/SHA-256", "PBKDF2/SHA-384", "PBKDF2/SHA-512")

# Where the dataset portal says Metax lives when its config does not say (it did on
# 2026-12-13: METAX_V3_DOMAIN_NAME "metax.fairdata.fi", METAX_V3_PORT 443).
_FAIRDATA_METAX_DOMAIN: Final = "metax.fairdata.fi"

# Etsin's client retries a refused request that names a Retry-After: three attempts in all,
# each wait 1.5x the last. Mirrored, plus a ceiling on every single wait (applied after the
# 1.5x, so no wait exceeds it), so that a confused server cannot park a build for hours on
# one header: at most two waits of two minutes per request.
_FAIRDATA_ATTEMPTS: Final = 3
_FAIRDATA_MAX_RETRY_AFTER: Final = 120.0

# Ceilings of this port's own, not the page's. One try at a challenge costs
# cost x ceil(keyLength / digest size) PBKDF2 iterations, and the time limit is checked
# between tries, so a challenge past these is refused up front rather than allowed to
# outrun that limit in a single call — or to crash it: hashlib takes neither iterations
# nor a key length past 2**31 - 1. Ten million iterations a try is 4,000 times what
# Fairdata asked on 2026-12-13 (2,500 iterations, a 32-byte key).
_FAIRDATA_MAX_ITERATIONS_PER_TRY: Final = 10_000_000
_FAIRDATA_MAX_KEY_LENGTH: Final = 1024


def _find_ready_package(payload) -> str | None:
    """Pull the name of the generated, ready-to-download WHOLE-dataset package out of a response.

    The live service returns a flat object for the whole dataset, and lists any packages
    generated for SUBSETS of it under ``partial`` (2026-12-13, sykezooscan2024)::

        {"package": "<pid>_nhungsie.zip", "status": "SUCCESS", "size": 79363785,
         "checksum": "sha256:…", "generated": "…", "initiated": "…", "dataset": "<pid>",
         "partial": [{"package": "<pid>_upvvvvsk.zip", "status": "SUCCESS", "size": 79362263,
                      "scope": ["/SYKE-plankton_ZooScan_2024/SYKE-plankton_ZooScan_2024.zip"], …}]}

    A partial package holds only the files in its ``scope``, so it is never a candidate,
    and neither is any other entry whose scope is not the whole dataset (``"/"``):
    taking one would import a subset under the dataset's name. Not hypothetical — this
    function used to search ``partial`` FIRST, and on that date it would have picked
    ``…_upvvvvsk.zip`` over the whole package.

    The ``complete`` and ``packages`` forms are kept because the endpoint is undocumented
    and its shape is the part most likely to move. Tolerant about SHAPE, strict about
    MEANING: only a package whose status says it is generated is accepted — an entry that
    states no status is not, since authorizing a package still being built would download
    a partial archive — and an unrecognised shape returns None so the caller raises with
    the manual fallback rather than guessing a package name.
    """
    if not isinstance(payload, dict):
        return None

    candidates = []
    # A single top-level package object: the shape the live service returns.
    if "package" in payload:
        candidates.append(payload)
    for key in ("complete", "packages"):
        value = payload.get(key)
        if isinstance(value, dict):
            candidates.extend(value.values())
        elif isinstance(value, list):
            candidates.extend(value)

    for entry in candidates:
        if not isinstance(entry, dict):
            continue
        if entry.get("scope") not in (None, "/", ["/"]):
            continue
        name = entry.get("package") or entry.get("filename") or entry.get("name")
        if not name:
            continue
        status = str(entry.get("status") or "").upper()
        if status in ("SUCCESS", "SUCCESSFUL", "COMPLETE", "COMPLETED", "READY", "GENERATED"):
            return name

    return None


def solve_fairdata_challenge(challenge, *, time_limit: float = 90.0, clock=time.monotonic) -> dict:
    """Solve one of Fairdata's download challenges, exactly as Etsin's own page does.

    Every POST to the Download API — asking for a package, authorizing its download —
    must carry a solved proof-of-work challenge (feature flag ``DOWNLOAD_CHALLENGES``, on
    since late 2026). Metax issues it, from ``POST /v3/download/challenges/create``::

        {"parameters": {"algorithm": "PBKDF2/SHA-256", "cost": 2500, "keyLength": 32,
                        "keyPrefix": "00", "nonce": "<32 hex>", "salt": "<32 hex>",
                        "expiresAt": <unix time>, "data": {"session": "<id>"}},
         "signature": "<64 hex>"}

    and solving it means finding the first counter for which
    ``PBKDF2(hash, password = nonce || counter, salt, iterations = cost, length = keyLength)``
    begins with ``keyPrefix``. The counter is appended to the nonce as a 4-byte big-endian
    unsigned integer. An even-length ``keyPrefix`` is compared as bytes, an odd-length one
    against the start of the key's hex.

    A port of the solver in Etsin's front-end bundle (an ALTCHA-style PBKDF2 scheme), read
    from https://etsin.fairdata.fi on 2026-12-13, validation and answer shape included:
    any other algorithm or a malformed field is refused rather than guessed at. It is
    stricter than the page in one respect only: a challenge so costly that a single try
    could outrun the time limit (``_FAIRDATA_MAX_ITERATIONS_PER_TRY``,
    ``_FAIRDATA_MAX_KEY_LENGTH``) is refused up front. At the cost Fairdata asked that
    day — 2,500 iterations and a one-byte prefix, ~256 tries expected — it takes a
    fraction of a second.

    Args:
        challenge: The challenge object, exactly as Metax returned it.
        time_limit: Seconds to search before giving up. 90 is the browser's own limit;
            a challenge stays valid for five minutes after it is issued.
        clock: Injected for tests.

    Returns:
        ``{"counter": int, "derivedKey": "<hex>", "time": <milliseconds>}`` — the solution
        that goes back to Etsin next to the challenge it solves.

    Raises:
        ValueError: The challenge is malformed or names something unsupported.
        TimeoutError: No solution within ``time_limit`` seconds.
    """
    parameters = challenge.get("parameters") if isinstance(challenge, dict) else None
    if not isinstance(parameters, dict):
        raise ValueError("the challenge has no parameters object")

    algorithm = parameters.get("algorithm")
    if algorithm not in FAIRDATA_CHALLENGE_ALGORITHMS:
        raise ValueError(f"unsupported algorithm {algorithm!r}; expected one of {', '.join(FAIRDATA_CHALLENGE_ALGORITHMS)}")

    cost = parameters.get("cost")
    key_length = parameters.get("keyLength", 32)
    for name, value in (("cost", cost), ("keyLength", key_length)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    digest = algorithm.split("/", 1)[1].replace("-", "").lower()  # "PBKDF2/SHA-256" -> "sha256"
    if key_length > _FAIRDATA_MAX_KEY_LENGTH:
        raise ValueError(f"keyLength {key_length:,} is past this solver's ceiling of {_FAIRDATA_MAX_KEY_LENGTH:,} bytes")
    per_try = cost * -(-key_length // hashlib.new(digest).digest_size)
    if per_try > _FAIRDATA_MAX_ITERATIONS_PER_TRY:
        raise ValueError(
            f"cost {cost:,} at keyLength {key_length} means {per_try:,} PBKDF2 iterations a try, past this "
            f"solver's ceiling of {_FAIRDATA_MAX_ITERATIONS_PER_TRY:,}"
        )

    prefix = parameters.get("keyPrefix")
    if not isinstance(prefix, str) or not re.fullmatch(r"[0-9a-fA-F]+", prefix):
        raise ValueError("keyPrefix must be a non-empty hex string")
    if len(prefix) > 2 * key_length:
        raise ValueError(f"keyPrefix ({len(prefix)} hex characters) is longer than the {key_length}-byte key")

    def _hex_bytes(name):
        value = parameters.get(name)
        if not isinstance(value, str) or len(value) % 2 or not re.fullmatch(r"[0-9a-fA-F]*", value):
            raise ValueError(f"{name} must be a hex string of even length")
        return bytes.fromhex(value)

    nonce, salt = _hex_bytes("nonce"), _hex_bytes("salt")
    prefix = prefix.lower()
    prefix_bytes = bytes.fromhex(prefix) if len(prefix) % 2 == 0 else None

    start = clock()
    for counter in range(2**32):
        key = hashlib.pbkdf2_hmac(digest, nonce + counter.to_bytes(4, "big"), salt, cost, key_length)
        if key.startswith(prefix_bytes) if prefix_bytes is not None else key.hex().startswith(prefix):
            # Milliseconds floored to one decimal: what the page reports, so the service
            # sees nothing it would not see from a browser.
            return {
                "counter": counter,
                "derivedKey": key.hex(),
                "time": math.floor((clock() - start) * 10_000) / 10,
            }
        if clock() - start > time_limit:
            raise TimeoutError(f"no solution after {counter + 1:,} tries in {time_limit:g}s")

    raise ValueError("no 32-bit counter solves this challenge")


def _retry_after_seconds(response) -> float | None:
    """How many seconds a refused response asks the client to wait, or None if it does not ask.

    ``Retry-After`` is either seconds or an HTTP date; both are honoured, as Etsin's client
    honours them. Never negative; :func:`_fairdata_retrying` caps what it actually waits.
    """
    value = (getattr(response, "headers", None) or {}).get("Retry-After")
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            seconds = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            return None
    if math.isnan(seconds):
        return None
    return max(seconds, 0.0)


def _fairdata_retrying(attempt, sleep):
    """Make a request, retrying it on a Retry-After the way Etsin's client does.

    ``attempt`` makes ONE request and returns its response. A refused response that names
    a Retry-After is retried after that wait times 1.5 per retry already made, three
    attempts in all, each wait capped at ``_FAIRDATA_MAX_RETRY_AFTER``. Returns the last
    response, refused or not: the caller decides what a refusal means.

    Each retry calls ``attempt`` again rather than resending what the last one sent, so an
    attempt that carries something single-use (a solved challenge) can build it afresh.
    """
    for retries_made in range(_FAIRDATA_ATTEMPTS):
        response = attempt()
        wait = None if response.ok else _retry_after_seconds(response)
        if wait is None or retries_made == _FAIRDATA_ATTEMPTS - 1:
            break
        sleep(min(wait * 1.5**retries_made, _FAIRDATA_MAX_RETRY_AFTER))
    return response


def _fairdata_metax_origin(config) -> str | None:
    """Where Metax lives, from Etsin's app config; None if that config is not the one expected.

    Expected means: a dict carrying ``ETSIN_CSRF_TOKEN``, and a Metax host and port, if it
    names them, that make a plain origin (``_FAIRDATA_METAX_DOMAIN`` when it names none).
    """
    if not isinstance(config, dict) or not config.get("ETSIN_CSRF_TOKEN"):
        return None
    domain = config.get("METAX_V3_DOMAIN_NAME") or _FAIRDATA_METAX_DOMAIN
    port = config.get("METAX_V3_PORT")
    if not isinstance(domain, str) or not re.fullmatch(r"[A-Za-z0-9.-]+", domain):
        return None
    if port in (None, "", 443, "443"):
        return f"https://{domain}"
    if isinstance(port, bool) or not re.fullmatch(r"[0-9]{1,5}", str(port)):
        return None
    return f"https://{domain}:{port}"


def _refusal_detail(response) -> str:
    """The service's own one-line reason for a refusal, when its body gives one."""
    try:
        body = response.json()
    except ValueError:
        return ""
    if isinstance(body, dict):
        for key in ("detail", "error", "message"):
            reason = " ".join(body[key].split()) if isinstance(body.get(key), str) else ""
            if reason:
                return f' ("{reason[:200]}")'
    return ""


def resolve_fairdata_download_url(
    pid: str,
    *,
    api_base: str = FAIRDATA_API_BASE,
    timeout: int = 3600,
    poll_attempts: int = 60,
    poll_interval: int = 10,
    source_url: str | None = None,
    user_agent: str | None = None,
    challenge_time_limit: float = 90.0,
    session=None,
    sleep=time.sleep,
) -> str:
    """Resolve a Fairdata dataset PID to a direct, authorized download URL.

    Fairdata serves no stable ``.zip`` link. A dataset is downloaded by asking the
    Download API to *package* it, waiting for that, then authorizing a single-use
    download. Since late 2026 the API also wants what Etsin's own page sends with each
    request that changes something: a session, two CSRF tokens and a solved proof-of-work
    challenge. This walks the flow the way that page does:

      1. ``GET  {etsin}/api/app_config``           — Etsin's CSRF token and feature flags,
         and where Metax lives (Etsin is the origin of ``api_base``)
      2. ``GET  {metax}/v3/auth/user``             — Metax's CSRF token; starts the
         anonymous session a challenge is bound to
      3. ``GET  {api_base}/requests?cr_id=<pid>``  — reuse a ready package if there is one
      4. ``POST {api_base}/requests``              — otherwise ask for one
      5. poll (3) until a package reports SUCCESS
      6. ``POST {api_base}/authorize``             — exchange it for a single-use URL
      7. return that URL

    Each POST attempt gets a challenge of its own (``POST {metax}/v3/download/challenges/create``,
    solved by :func:`solve_fairdata_challenge`) and an Etsin token re-read from (1), so a
    long wait for a package cannot leave either stale — and a POST retried on a Retry-After
    never resends a challenge it has already spent.

    What the service insists on, each learned from a refusal on 2026-12-13:

      * ONE cookie session across both hosts: a challenge is bound to the session it was
        issued to.
      * a Metax session a few seconds old before it may have a challenge —
        ``403 "Session too new, try again later"`` with ``Retry-After: 5``. Every request
        here honours Retry-After as Etsin's client does — three attempts in all, each wait
        1.5x the last — with each wait capped at two minutes (:func:`_fairdata_retrying`).
      * on Etsin POSTs, ``X-CSRFToken`` (Etsin's token), ``X-Metax-CSRFToken`` (Metax's) and
        a ``Referer`` on the Etsin site — without it, ``400 "The referrer header is missing"``.
      * any User-Agent but requests' default, which the front end answers with 403.

    VERIFIED end to end against the live service on 2026-12-13 with
    ``6fa42787-9772-41a5-a6fc-0dde489ed908`` (SYKE ZooScan 2024): the challenge was solved
    in 0.1 s, authorization returned a URL, and the 79,363,785-byte download matched the
    sha256 step (3) declared. Recorded shapes::

        GET  /requests?cr_id=<pid>
          -> {"package": "<pid>_nhungsie.zip", "status": "SUCCESS", "size": 79363785,
              "checksum": "sha256:…", "generated": "…", "initiated": "…",
              "dataset": "<pid>", "partial": [<subset packages; see _find_ready_package>]}
        POST /requests {"cr_id": "<pid>", "challenge": {"challenge": …, "solution": …}}
          -> the same fields, without "partial", plus "created": false when the package
             already existed (and "status": "SUCCESS" with it)
        POST /authorize {"cr_id": "<pid>", "package": "<name>",
                         "challenge": {"challenge": <as issued>, "solution": <solved>}}
          -> {"url": "https://download.fairdata.fi:443/download?token=<jwt>"}

    Unchanged since the API this replaced (``/api/download``, verified 2026-08-01): the
    query/body parameter is ``cr_id`` (``dataset`` is rejected as an unknown field), and
    ``authorize`` returns a ready ``url`` rather than a bare token — ``/download`` accepts
    only ``token``, so the URL must not be reassembled from parts.

    Etsin has yet another download service behind a flag (``DOWNLOAD_SERVICE_V3``, off on
    2026-12-13). If that one replaces this, expect the flow to move again; every failure
    below says what to do meanwhile.

    Args:
        pid: The dataset persistent identifier (the Etsin dataset id).
        api_base: Download API root. Overridable so a contract change, a mirror or a
            test double needs no code edit; the Etsin site is its origin.
        timeout: Per-request timeout in seconds.
        poll_attempts: How many times to poll for package generation before giving up.
        poll_interval: Seconds between polls.
        source_url: Landing page, quoted in the error so the fallback is actionable.
        user_agent: Identify as this; ``None`` means :func:`default_user_agent`. Not
            "whatever requests sends": that is the one identity Fairdata refuses.
        challenge_time_limit: Seconds allowed to solve each challenge.
        session: ``requests``-compatible session; defaults to a fresh one. It must keep
            cookies: the flow is one session from the first request to the last.
        sleep: Injected for tests, so polling and Retry-After do not actually wait.

    Returns:
        A single-use URL that downloads the packaged dataset.

    Raises:
        FairdataResolutionError: On any unexpected response, a challenge that cannot be
            solved, or a package not ready within ``poll_attempts * poll_interval`` seconds.
    """
    manual_hint = (
        f"Download the archive by hand from {source_url or 'the dataset landing page'} and point "
        f"dataset_import.manual_download_local_file_names at it."
    )
    user_agent = user_agent or default_user_agent()
    client = session or requests.Session()
    etsin = "{0.scheme}://{0.netloc}".format(urlsplit(api_base))

    def _json(response, what):
        if not response.ok:
            reason = _refusal_detail(response)
            blocked = (
                f" A bare 403 is also how the service refuses a User-Agent it blocks: this run sent {user_agent!r}, "
                f"and dataset_import.http_user_agent overrides it."
                if response.status_code == 403 and not reason
                else ""
            )
            raise FairdataResolutionError(
                f"Fairdata {what} returned HTTP {response.status_code}{reason} for dataset «{pid}».{blocked} {manual_hint}"
            )
        try:
            return response.json()
        except ValueError as e:
            raise FairdataResolutionError(f"Fairdata {what} returned a non-JSON body for «{pid}». {manual_hint}") from e

    def _send(method, url, headers=None, **kwargs):
        """One request, once, as this run identifies itself."""
        return getattr(client, method)(url, headers={"User-Agent": user_agent, **(headers or {})}, timeout=timeout, **kwargs)

    def _call(method, url, what, headers=None, **kwargs):
        """One request, as JSON, retried on a Retry-After the way Etsin's client retries it."""
        return _json(_fairdata_retrying(lambda: _send(method, url, headers, **kwargs), sleep), what)

    def _changed(what):
        return FairdataResolutionError(
            f"Fairdata's {what} for «{pid}» did not have the expected shape: the service changed. {manual_hint}"
        )

    def _etsin_config():
        """Etsin's app config, and the Metax origin it names."""
        config = _call("get", f"{etsin}/api/app_config", "app config")
        metax = _fairdata_metax_origin(config)
        if metax is None:
            raise _changed("app config")
        return config, metax

    try:
        config, metax = _etsin_config()
        flags = config.get("FLAGS")
        # Obey the service's own switch, as its page does; when it states none, assume the
        # requirement that held on 2026-12-13.
        challenges = bool(flags.get("DOWNLOAD_CHALLENGES", True)) if isinstance(flags, dict) else True

        user = _call("get", f"{metax}/v3/auth/user", "session start")
        metax_token = user.get("metax_csrf_token") if isinstance(user, dict) else None
        if not metax_token:
            raise _changed("session start")

        def _solved_challenge():
            """A fresh challenge from Metax, with its solution, as an Etsin POST carries them."""
            issued = _call(
                "post",
                f"{metax}/v3/download/challenges/create",
                "challenge",
                headers={"X-CSRFToken": metax_token},
            )
            try:
                solution = solve_fairdata_challenge(issued, time_limit=challenge_time_limit)
            except (ValueError, TimeoutError) as e:
                raise FairdataResolutionError(
                    f"Could not solve Fairdata's download challenge for «{pid}»: {e}. {manual_hint}"
                ) from e
            return {"challenge": issued, "solution": solution}

        def _post(url, body, what):
            """POST to Etsin with everything its page would send, a solved challenge included.

            Each attempt starts afresh — Etsin's token re-read, a new challenge solved —
            because a challenge is single-use and expires about five minutes after it is
            issued: the one a refused attempt carried may already be spent.
            """

            def attempt():
                etsin_token = _etsin_config()[0]["ETSIN_CSRF_TOKEN"]
                payload = {**body, "challenge": _solved_challenge()} if challenges else body
                return _send(
                    "post",
                    url,
                    json=payload,
                    headers={
                        "X-CSRFToken": etsin_token,
                        "X-Metax-CSRFToken": metax_token,
                        "Referer": f"{etsin}/dataset/{pid}",
                    },
                )

            return _json(_fairdata_retrying(attempt, sleep), what)

        status = _call("get", f"{api_base}/requests", "request status", params={"cr_id": pid})
        package = _find_ready_package(status)

        if package is None:
            # Asking for a package that already exists is harmless — the service returns
            # the existing one with "created": false — so this is safe to reach.
            package = _find_ready_package(_post(f"{api_base}/requests", {"cr_id": pid}, "package request"))

            for _ in range(poll_attempts):
                if package is not None:
                    break
                sleep(poll_interval)
                status = _call("get", f"{api_base}/requests", "request status", params={"cr_id": pid})
                package = _find_ready_package(status)

        if package is None:
            raise FairdataResolutionError(
                f"Fairdata did not report a ready package for «{pid}» after "
                f"{poll_attempts * poll_interval}s. Large datasets can take longer — raise "
                f"dataset_import.fairdata_poll_attempts, or {manual_hint[0].lower() + manual_hint[1:]}"
            )

        authorized = _post(f"{api_base}/authorize", {"cr_id": pid, "package": package}, "authorization")
        # The service hands back a complete single-use URL. Do NOT rebuild it from
        # parts: /download accepts only `token`, and rejects `dataset` and `file` as
        # unknown fields, so a reassembled URL is a 400.
        url = authorized.get("url") if isinstance(authorized, dict) else None
        if not url:
            raise FairdataResolutionError(
                f"Fairdata authorization returned no download url for «{pid}» (package {package!r}). {manual_hint}"
            )

    except requests.RequestException as e:
        raise FairdataResolutionError(f"Could not reach the Fairdata API for «{pid}»: {e}. {manual_hint}") from e
    finally:
        if session is None:
            client.close()

    return url


# --------------------------------------------------------------------- pre-flight ---
#
# Checking that a source COULD be imported, without importing it. The three questions a
# build actually fails on are: is the archive reachable, is the hand-downloaded file
# there, and is what comes back a file rather than a login page. All three are
# answerable in one request per target, which is what makes a whole-registry pre-flight
# cost seconds instead of the hours the real download takes.

# HTTP statuses that mean "this server does not do HEAD", not "this file is missing".
# Kept as a named constant because the fallback below is the difference between a
# correct pre-flight and one that reports half the registry as broken: darchive
# (WHOI) and dbarchive (JEDI) both answer a plain HEAD with a refusal and the file
# with a ranged GET.
HEAD_UNSUPPORTED_STATUSES: Final = frozenset({400, 401, 403, 405, 406, 501})

# Appended to the verdict when a host refuses the client rather than reporting a missing
# file. Deliberately NOT worked around with a spoofed User-Agent: the probe's job is to
# predict what the DOWNLOAD will do, and the download is an equally non-browser-like
# Python client (datasets' DownloadManager -> fsspec -> aiohttp).
#
# Measured against darchive.mblwhoilibrary.org (whoi) on 2026-08-04, because this is
# exactly the case that looks like a false alarm — the URL opens perfectly in a browser:
#
#     curl (its own UA)              -> 302 then 206, application/zip, 1,158,978,503 bytes
#     requests, UA python-requests   -> connection dropped
#     requests, UA datasets/5.0.0…   -> connection dropped
#     requests, no UA / Chrome UA    -> connection dropped
#     aiohttp, default UA            -> ServerDisconnectedError
#     fsspec .info()/.open()         -> FileNotFoundError   <- what a real run hits first
#
# So "it works in my browser" is not evidence the run would work, which is why the hint
# says so outright rather than leaving the user to conclude the pre-flight is broken.
BLOCKED_HINT: Final = (
    "the host may be down, slow (raise check_timeout), or refusing this client. A 403 or a dropped connection is what "
    "User-Agent, IP or region filtering looks like, and such a URL often still opens fine in a BROWSER — which is not "
    "evidence a run would work, because the download speaks the same non-browser Python client this probe does. Retry "
    "from another network, or point dataset_import.manual_download_local_file_names at a copy fetched by hand"
)


@dataclass(frozen=True)
class ProbeResult:
    """The verdict on ONE thing a real import would have to obtain.

    Attributes:
        kind: How it is obtained — ``url``, ``file`` (hand-downloaded), ``bundled``
            (shipped inside the package) or ``fairdata`` (packaged on demand by the
            Etsin Download API). ``none`` means the source declares no way to get its
            data at all, which is a configuration error rather than a reachability one.
        location: The URL, path or dataset PID that was checked.
        ok: Whether a real run could obtain it.
        detail: One line for the report, e.g. ``HTTP 200, application/zip, 492.4 MB``.
        size: Total bytes when the server (or the filesystem) discloses it, else None.
            Summed across a run to estimate how much disk the build needs.
        warning: Set when the target answered but the answer is suspect — an HTML body
            where an archive was expected, a package not yet generated. Not a failure:
            it is reported and the run continues.
    """

    kind: str
    location: str
    ok: bool
    detail: str
    size: Optional[int] = None
    warning: Optional[str] = None


def _as_uri_list(value) -> list[str]:
    """Normalise a ``download_uris`` value to a list of URLs.

    Sources declare it three ways — a bare string (zoolake), a list (whoi's nine
    release archives), and the empty string (sykezooscan2024, which resolves its
    download through Fairdata instead). Iterating the bare string would probe one URL
    per character, so the string case is special-cased rather than left to ``list()``.
    Hydra hands these over as ``ListConfig`` unless converted, so no ``isinstance(...,
    list)`` test is used.
    """
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


_ETAG_SUFFIX = re.compile(r"\.[0-9a-f]{64}")


def cached_blobs(directory: Path, url: str) -> list[Path]:
    """The completed downloads of ``url`` in the ``datasets`` cache at ``directory``, newest first.

    The ``datasets`` cache names a download after the sha256 of its URL, plus
    ``.<sha256 of the ETag>`` when the server sent one (``DownloadConfig.use_etag``
    defaults to true), so a file that changed upstream leaves one blob per version. It
    writes to ``<blob>.incomplete`` and renames only once the download is complete, so a
    blob that exists is a whole file.

    No request is made: this is how an importer finds the archive an earlier run fetched
    from the publisher, and how ``pz_backup_sources`` finds the same file to copy.
    """
    prefix = hash_url_to_filename(url)
    blobs = []
    for candidate in Path(directory).glob(f"{prefix}*"):
        rest = candidate.name[len(prefix) :]
        if (not rest or _ETAG_SUFFIX.fullmatch(rest)) and candidate.is_file():
            blobs.append(candidate)
    return sorted(blobs, key=lambda blob: blob.stat().st_mtime_ns, reverse=True)


@dataclass(frozen=True)
class ArchiveMirror:
    """A copy of a source's archive that we keep, pinned so its bytes cannot change unseen.

    Attributes:
        url: Where the copy is served. Pin it to an immutable revision (a Hugging Face
            commit hash, a Zenodo record file): the checksum below catches a moved
            target, but only an immutable URL keeps it from moving at all.
        sha256: Hex digest of the archive's exact bytes. Verified on every download and
            before every reuse of a copy already on disk.
        size: Exact byte count. Checked against the server's ``Content-Length`` before
            anything is downloaded, and by the pre-flight without downloading.
    """

    url: str
    sha256: str
    size: int

    @property
    def filename(self) -> str:
        """The archive's file name, the last segment of the URL's path."""
        return urlsplit(self.url).path.rsplit("/", 1)[-1]


class ArchivePinMismatchError(RuntimeError):
    """The server answered in full, with bytes other than the pinned archive.

    Not retried: asking again returns the same bytes. A body merely SHORT of the pinned
    size is a truncated transfer, a plain RuntimeError, and is retried as usual.
    """


def file_sha256(path: Path) -> str:
    """Hex sha256 of a file's bytes, read in chunks."""
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _pin_mismatch(path: Path, *, sha256: Optional[str], size: Optional[int]) -> Optional[str]:
    """Why the file at ``path`` is not the pinned archive, or None when it is (or nothing is pinned).

    The size is compared first, so a wrong file usually costs a ``stat`` and not a hash.
    """
    if size and path.stat().st_size != size:
        return f"it holds {path.stat().st_size} bytes, the pin says {size}"
    if sha256 and file_sha256(path) != sha256:
        return "its sha256 is not the pinned one"
    return None


def class_tree_files(root: Path) -> list[tuple[str, Path]]:
    """``[(relative path, path)]`` of the files a class-folder copy carries, sorted by path.

    The non-dot folders directly under ``root`` are the classes, and every file inside
    them whose path has no dot-component counts. So macOS's ``._*`` and ``.DS_Store``
    are left out, as :func:`copytree_filtered` leaves them out of the copy.
    ``scripts/mirror_planktonset1.py`` packages exactly these files, by the same rule.
    """
    files = []
    for klass in sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")):
        for path in klass.rglob("*"):
            relative = path.relative_to(root)
            if path.is_file() and not any(part.startswith(".") for part in relative.parts):
                files.append((relative.as_posix(), path))
    return sorted(files)


def class_tree_digest(files: list[tuple[str, Path]]) -> str:
    """sha256 over ``"<sha256>  <relative path>\\n"`` for each of ``files``, in path order.

    ``files`` is :func:`class_tree_files`' result. The digest changes when any image's
    bytes, name or class does, and on nothing else: not on tar layout, compression, file
    times or the folders around the classes. That is what lets a tree rebuilt from any
    route be compared with the published one. ``scripts/mirror_planktonset1.py`` computes
    the same value (``tree_digest``); a test pins the two equal.
    """
    digest = hashlib.sha256()
    for relative, path in sorted(files):
        digest.update(f"{file_sha256(path)}  {relative}\n".encode("utf-8", "surrogateescape"))
    return digest.hexdigest()


def parse_archive_mirrors(value) -> list[ArchiveMirror]:
    """Validate an ``archive_mirrors`` config value into a list of :class:`ArchiveMirror`.

    Every entry must carry a URL, a sha256 and a size. A mirror without a pin is refused
    rather than tried: the point of a mirror we keep is that what it serves is checked
    against what we uploaded, and an unpinned one would hand an import whatever the URL
    happens to return. Checked when the importer is built, so a typo in the config
    fails at once instead of after a download.

    Raises:
        ValueError: Naming the entry and what is wrong with it.
    """
    if not value:
        return []

    mirrors = []
    for index, entry in enumerate(value):
        where = f"archive_mirrors[{index}]"
        try:
            url, sha256, size = entry["url"], entry["sha256"], entry["size"]
        except (KeyError, TypeError) as e:
            raise ValueError(f"{where} must be a mapping with url, sha256 and size; got {entry!r}") from e

        if not isinstance(url, str) or urlsplit(url).scheme not in ("http", "https"):
            raise ValueError(f"{where}.url must be an http(s) URL; got {url!r}")
        if not urlsplit(url).path.endswith((".tar.gz", ".tgz")):
            raise ValueError(f"{where}.url must name a .tar.gz archive; got {url!r}")
        if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise ValueError(f"{where}.sha256 must be 64 lowercase hex digits; got {sha256!r}")
        # bool is an int subclass, and `size: true` is a typo rather than a byte count.
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f"{where}.size must be a positive byte count; got {size!r}")

        mirrors.append(ArchiveMirror(url=url, sha256=sha256, size=size))
    return mirrors


def _content_type(response) -> str:
    """The bare media type of a response, without parameters (``; charset=utf-8``)."""
    return (response.headers.get("Content-Type", "").split(";")[0].strip() or "unknown").lower()


# The least time, in seconds, the pre-flight waits for a metadata URL, whatever check_timeout says.
METADATA_PROBE_TIMEOUT: Final = 90


def probe_url(url: str, *, timeout: int = 30, session=None, user_agent: Optional[str] = None) -> ProbeResult:
    """Check that ``url`` would download, without downloading it.

    HEAD first, then — if the server refuses it, answers with an error, or does not
    answer at all — a one-byte ranged GET. The fallback is not defensive programming: it
    is how the JEDI archive was verified by hand on 2026-08-01 ("HTTP 206 on a range
    request, application/zip"), and several of these data portals refuse or ignore a HEAD
    while serving the file perfectly to a GET. Reporting those as unreachable would make
    the pre-flight worse than useless — it would send someone hunting a download that
    works.

    A 2xx whose body is HTML is reported as ``ok`` with a warning rather than a failure:
    it is what a login wall, a "dataset has moved" notice or an anti-bot interstitial
    looks like, and only a human can tell which.

    Args:
        url: The URL a real run would fetch.
        timeout: Per-request timeout in seconds.
        session: ``requests``-compatible session; defaults to the module-level
            ``requests``. Injected by the caller so one connection pool (and one test
            double) serves a whole registry sweep.
        user_agent: Identify as this. Callers pass the importer's ``http_user_agent``,
            the same value the real download sends — a probe that identified itself
            differently from the downloader would be answering a different question, and
            on at least one of these hosts a different answer.

    Returns:
        A :class:`ProbeResult` of kind ``url``. Never raises for a network problem —
        an unreachable host is a verdict, not an exception, since the point is to
        report every target rather than stop at the first bad one.
    """
    requester = session or requests
    headers = {"User-Agent": user_agent} if user_agent else {}

    response, head_failure, used_ranged_get = None, None, False
    try:
        response = requester.head(url, headers=headers, allow_redirects=True, timeout=timeout)
    except requests.RequestException as e:
        # NOT a verdict, so it does not return here. Measured against the live hosts on
        # 2026-08-03: NCEI (planktonset1.0) times out on a HEAD and answers the one-byte
        # GET below in under a second, and darchive (WHOI) closes the HEAD connection
        # without answering. Taking a HEAD that RAISES as the answer called 10 of the 22
        # archives broken; the GET then reached all but the 9 that are genuinely refused.
        head_failure = e

    if response is None or response.status_code in HEAD_UNSUPPORTED_STATUSES or not response.ok:
        try:
            used_ranged_get = True
            response = requester.get(
                url,
                headers={**headers, "Range": "bytes=0-0"},
                stream=True,
                allow_redirects=True,
                timeout=timeout,
            )
            # Only the headers are wanted; closing here returns the connection to the
            # pool without pulling the body of a multi-gigabyte archive.
            response.close()
        except requests.RequestException as e:
            detail = f"unreachable — {type(e).__name__}: {e}"
            if head_failure is not None:
                detail += f" (HEAD failed too: {type(head_failure).__name__})"
            return ProbeResult(kind="url", location=url, ok=False, detail=f"{detail}. {BLOCKED_HINT}")

    length = response.headers.get("Content-Length", "")
    size = int(length) if length.isdigit() else None

    if response.status_code == 206:
        # On a ranged reply Content-Length is the length of the RANGE (one byte), not
        # of the file. The total is the part after the slash in Content-Range.
        total = response.headers.get("Content-Range", "").rpartition("/")[2]
        size = int(total) if total.isdigit() else None

    content_type = _content_type(response)
    ok = response.status_code in (200, 206)

    detail = f"HTTP {response.status_code}, {content_type}"
    if size is not None:
        detail += f", {naturalsize(size)}"
    if not ok and response.status_code in (401, 403):
        detail += f". {BLOCKED_HINT}"

    # Accumulated, not assigned: these conditions co-occur. planktonset1.0's NCEI endpoint
    # triggers BOTH of the new ones at once, and the HTML test double below discloses no
    # Content-Length either — so an implementation that overwrote would silently drop the
    # warning a caller was already relying on.
    warnings = []
    if ok and content_type.startswith("text/html"):
        warnings.append(
            "the server returned an HTML page, not a file — a login wall, a moved-dataset notice or an interstitial"
        )
    if ok and used_ranged_get and response.status_code == 200:
        # A server honouring Range answers 206. Answering 200 to `Range: bytes=0-0` means
        # it ignored the header and is streaming the whole file, so NOTHING downstream can
        # resume this download: every retry restarts at byte 0. Measured on NCEI
        # (planktonset1.0) 2026-08-27, where that turns a ~1h transfer into an all-or-
        # nothing one. Reported, not failed — the URL does serve the file.
        warnings.append(
            "the server ignored Range (answered 200, not 206), so an interrupted download cannot resume "
            "and every retry restarts from the beginning"
        )
    if ok and size is None:
        # No Content-Length (typically Transfer-Encoding: chunked) means no layer can tell
        # a complete download from one that stopped early, and the target contributes 0 to
        # the run's disk estimate.
        warnings.append(
            "the server disclosed no size, so a truncated download cannot be detected and this target adds "
            "nothing to the disk estimate"
        )

    return ProbeResult(kind="url", location=url, ok=ok, detail=detail, size=size, warning="; ".join(warnings) or None)


def probe_local_file(path, *, kind: str = "file") -> ProbeResult:
    """Check a file a real import would read from disk (hand-downloaded or bundled).

    A ``.zip`` is additionally opened for its central directory: an archive truncated by
    an interrupted download passes an existence check and then fails hours later inside
    ``extract``, which is exactly the failure this pre-flight exists to move forward.
    """
    path = Path(path)

    if not path.exists():
        return ProbeResult(kind=kind, location=str(path), ok=False, detail="not on disk")

    size = path.stat().st_size

    if path.suffix.lower() == ".zip" and not is_zipfile(path):
        return ProbeResult(
            kind=kind,
            location=str(path),
            ok=False,
            detail=f"{naturalsize(size)} on disk but NOT a readable zip (truncated or partially downloaded?)",
            size=size,
        )

    return ProbeResult(kind=kind, location=str(path), ok=True, detail=f"on disk, {naturalsize(size)}", size=size)


def probe_archive_mirror(
    mirror: ArchiveMirror, *, timeout: int = 30, session=None, user_agent: Optional[str] = None
) -> ProbeResult:
    """Check that ``mirror`` would download, and that it serves the size it is pinned to.

    :func:`probe_url` decides reachability. On top of that, a size the server discloses
    must equal the pinned one: a different size means the URL serves a different file,
    which the real download would refuse after fetching it, so the pre-flight refuses it
    first. A server that discloses no size is passed with a warning, as by
    :func:`probe_url`; the real download still checks the checksum.
    """
    result = replace(probe_url(mirror.url, timeout=timeout, session=session, user_agent=user_agent), kind="mirror")

    if not result.ok and result.detail.startswith(("HTTP 401", "HTTP 404")):
        # Hugging Face answers 401 for a repository that is private, gated or missing,
        # and 404 for a file the pinned revision does not hold. probe_url's hint about
        # User-Agent filtering does not apply to either, so it is replaced, not extended.
        status = result.detail.split(". ", 1)[0]
        return replace(
            result,
            detail=f"{status} — the mirror must be public and ungated, and the pinned revision must hold this file",
        )

    if result.ok and result.size is not None and result.size != mirror.size:
        return replace(
            result,
            ok=False,
            detail=(f"{result.detail}, but the pin says {mirror.size} bytes — this URL no longer serves the pinned archive"),
        )
    return result


def probe_fairdata_package(
    pid: str,
    *,
    api_base: str,
    timeout: int = 30,
    session=None,
    user_agent: Optional[str] = None,
    sleep=time.sleep,
) -> ProbeResult:
    """Check the Fairdata Download API can serve ``pid``, WITHOUT asking it to package.

    Runs the read-only half of :func:`resolve_fairdata_download_url`'s flow, the three
    GETs that come before anything is asked of the service, and stops there:

      1. ``GET {etsin}/api/app_config``           — Etsin's CSRF token, and where Metax lives
      2. ``GET {metax}/v3/auth/user``             — Metax's CSRF token
      3. ``GET {api_base}/requests?cr_id=<pid>``  — whether a package is ready

    The POSTs are NOT exercised — a challenge from Metax, a package request, the
    authorization. Each makes the service do something: asking for a package occupies
    someone else's infrastructure (for minutes, on a dataset this size), and the other two
    issue single-use tokens nobody would use. So a pass means the service is reachable,
    answers in the shapes the resolver expects, and does not refuse this client; it does
    not promise that a challenge will be solvable or an authorization granted.

    Sent AS the download identifies itself (``user_agent``; ``None`` means
    :func:`default_user_agent`, as it does for the resolver), and a refusal that names a
    Retry-After is waited out exactly as the resolver waits it out
    (:func:`_fairdata_retrying`). It used to send requests' default, which the front end
    answers with a 403 for every path — the very 403 a 2026-12-13 pre-flight reported for
    both Fairdata sources, besides the API having moved.

    For these three requests the verdict follows the resolver's own contract: ``_json``
    there raises for ANY non-OK response left after its retries, so any such response
    here is a blocking failure — a real run would stop at the same request. Reporting a
    404 as "no package yet" instead looked reasonable and was wrong: probing the base URL
    this importer shipped with returned nginx's 404 page for every path, which that
    reading turned into a pass for a source that could not be downloaded at all.

    A 200 that simply names no ready package IS ``ok`` with a warning: that is the normal
    state for a dataset nobody has requested lately, and a real run would ask for one.
    """
    requester = session or requests
    user_agent = user_agent or default_user_agent()
    etsin = "{0.scheme}://{0.netloc}".format(urlsplit(api_base))

    def _failed(detail):
        return ProbeResult(kind="fairdata", location=pid, ok=False, detail=detail)

    def _get(url, **kwargs):
        """The JSON ``url`` answers with, or the failed ProbeResult that reports why not."""
        try:
            response = _fairdata_retrying(
                lambda: requester.get(url, headers={"User-Agent": user_agent}, timeout=timeout, **kwargs), sleep
            )
        except requests.RequestException as e:
            return _failed(f"{url} unreachable — {type(e).__name__}: {e}")

        if not response.ok:
            reason = _refusal_detail(response)
            retry_after = (getattr(response, "headers", None) or {}).get("Retry-After")
            detail = f"{url} returned HTTP {response.status_code}{reason}"
            if retry_after is not None:
                detail += f" (Retry-After: {retry_after}; still refused after {_FAIRDATA_ATTEMPTS} attempts)"
            detail += ", which is what a real run would get"
            if response.status_code == 404:
                detail += " — the dataset PID or fairdata_api_base is wrong, or the service moved"
            elif response.status_code == 403 and not reason:
                detail += (
                    f" — the service may be refusing this User-Agent ({user_agent!r}; "
                    f"dataset_import.http_user_agent overrides it)"
                )
            return _failed(detail)

        try:
            return response.json()
        except ValueError:
            return _failed(f"{url} returned a non-JSON body")

    config = _get(f"{etsin}/api/app_config")
    if isinstance(config, ProbeResult):
        return config
    metax = _fairdata_metax_origin(config)
    if metax is None:
        return _failed(
            f"{etsin}/api/app_config did not have the expected shape (a CSRF token, a plain Metax host): "
            f"the service changed, and a real run would stop there"
        )

    user = _get(f"{metax}/v3/auth/user")
    if isinstance(user, ProbeResult):
        return user
    if not isinstance(user, dict) or not user.get("metax_csrf_token"):
        return _failed(
            f"{metax}/v3/auth/user did not have the expected shape (a CSRF token): "
            f"the service changed, and a real run would stop there"
        )

    url = f"{api_base}/requests"
    payload = _get(url, params={"cr_id": pid})
    if isinstance(payload, ProbeResult):
        return payload

    package = _find_ready_package(payload)
    if package is None:
        return ProbeResult(
            kind="fairdata",
            location=pid,
            ok=True,
            detail=f"{url} reachable, no ready package reported",
            warning="a real run would ask the service to package this dataset first, which can take minutes",
        )

    size = payload.get("size") if isinstance(payload, dict) else None
    size = size if isinstance(size, int) else None
    detail = f"package {package} ready" + (f", {naturalsize(size)}" if size else "")
    return ProbeResult(kind="fairdata", location=pid, ok=True, detail=detail, size=size)


def is_valid_image_file(image_filename):
    """Return True if PIL can open and crop the file, i.e. it is a readable image.

    A crop is used rather than ``Image.verify()`` because ``verify`` misses some
    corruption cases; cropping forces the decoder to touch pixel data.
    """
    try:
        with Image.open(image_filename) as img:
            # img.verify() seems not to be enough to check all cases,
            # cropping image should do.
            img.crop((5, 5, 5, 5))
        return True
    except (IOError, SyntaxError):
        return False


@dataclass
class DatasetImporter(MetadataExtractor):
    """Abstract base for importing a public plankton dataset into HuggingFace format.

    Each concrete subclass corresponds to one source dataset and need only implement
    :meth:`_prepare_imagefolder`, which normalizes that source's extracted layout into
    a torchvision-style imagefolder (``<root>/<split>/<class>/*`` or
    ``<root>/<class>/*``). The base class drives the shared lifecycle in
    :meth:`import_dataset`: download + extract, prepare the imagefolder, optionally
    validate image integrity, load it as a HuggingFace ``imagefolder`` dataset, push to
    the Hub (gated on ``push_to_hub``), then clean up intermediate files.

    Subclasses may also override :meth:`_download_and_extract` when the source is not a
    plain set of ``download_uris`` (e.g. a bundled zip).

    Key fields:
        data_dir: Root directory for raw downloads and the prepared imagefolder.
        human_readable_name: Display name used in the dataset card.
        download_uris: Source URLs to download and extract.
        push_to_hub: Master gate for any Hub push; when False the push is skipped.
        hf_dataset_name / hf_org_name / hf_token / hf_private: Hub target + auth.
        force_download / resume_download / force_imagefolder_preparation: Re-run gates
            controlling whether downloads and imagefolder preparation are redone.
        manual_download_local_file_names: Pre-downloaded archives to use instead of
            fetching ``download_uris``.
        raw_files_from / backup_source / backup_pins: Whether the raw files come from
            the pinned backup of the sources (the default), from it alone, or from
            their publishers; and which folder of that backup is this source's.
        check_image_file_integrity: When True, drop unreadable images before loading.
        cleanup_after_processing: When True, remove raw/intermediate files at the end.
        description / license / citation_* / source_url / paperswithcode_id / arxiv_id:
            Dataset-card metadata.

    Instance attributes set in ``__post_init__``: ``imagefolder_dir`` and ``raw_dir``
    (both derived from ``data_dir`` and the lowercased class name), plus
    ``extracted_dirs``, ``download_manager``, and ``hf_dataset`` placeholders; and
    ``backup``, this source's slice of the backup pins
    (:class:`~planktonzilla.dataset_import.source_backup.SourceBackup`), or None when no
    backup is in use.

    A subclass that obtains a file of its own (outside ``download_uris``) takes it from
    the backup through the same few methods the base class uses: :meth:`fetch_uris` for
    a file its publisher serves at a URL, :meth:`fetch_from_backup` for any other pinned
    file, and :meth:`target_for` / :meth:`backup_target` with
    :meth:`backup_fallback_targets` to describe it to the pre-flight.
    """

    # Whether this importer's _download_and_extract tries ``archive_mirrors``. A ClassVar,
    # so not a dataclass field: it describes the code, not a config choice.
    SUPPORTS_ARCHIVE_MIRRORS: ClassVar[bool] = False

    data_dir: Path

    human_readable_name: str = None
    download_uris: list[str] = None

    push_to_hub: Optional[bool] = False
    hf_dataset_name: Optional[str] = None
    hf_private: Optional[bool] = True
    # Kept out of the dataclass repr: pytest prints the repr of an importer for a failed
    # assertion on one of its bound methods, and a log line that formats one would too.
    hf_token: str = field(default=None, repr=False)
    hf_org_name: str = None

    show_progress: Optional[bool] = True
    # null -> cpu_count(), resolved in __post_init__. Two reasons it is not simply
    # `= cpu_count()` here: a dataclass default is evaluated once at IMPORT time, so the
    # value would be baked in when the module is first loaded; and the field has to be
    # declared in configs/dataset_import/default.yaml to be overridable at all, where a
    # concrete default would then hard-code this machine's core count into the config.
    num_proc: Optional[int] = None

    # How many requests extract_metadata may have in flight at a metadata service.
    metadata_workers: Optional[int] = 8

    # download-related configs
    force_download: Optional[bool] = False
    resume_download: Optional[bool] = True
    force_imagefolder_preparation: Optional[bool] = True
    max_download_retries: Optional[int] = 5
    http_timeout: Optional[int] = 3600
    # Sent on every download AND on every pre-flight probe, so the two cannot disagree
    # about what the server will do. null -> default_user_agent(); see it for why leaving
    # this unset is not the neutral option it looks like.
    http_user_agent: Optional[str] = None
    push_to_hub_retries: Optional[int] = 10
    check_image_file_integrity: Optional[bool] = False

    # if we have manually downloaded the files add the archives here
    manual_download_local_file_names: str | list[str] = None

    # Where a human obtains the archives named above, and anything they need to know to
    # do it (a login, a "request access" step, an unstable direct link). Purely
    # informational: it is what missing_manual_downloads() reports, so a missing file
    # produces instructions instead of an error from inside extract().
    manual_download_url: str = None
    manual_download_notes: str = None

    # Where the raw files come from (source_backup.RAW_FILES_FROM). Every source's files
    # are copied, unmodified, to one Hub dataset repo by pz_backup_sources, and pinned by
    # size and sha256 in raw_backup_pins.json:
    #   backup       the pinned copy; a file the backup cannot serve (no access to the
    #                gated repo, Hub unreachable, file gone, bytes not the pinned ones) is
    #                fetched from its publisher instead, with a warning that says why.
    #   backup_only  the pinned copy or an error: no request reaches a publisher.
    #   origin       the publisher only, as if there were no backup.
    # A hand-downloaded archive shadows all three, as it shadows download_uris.
    raw_files_from: str = "backup"
    # The pins file to read; null -> source_backup.DEFAULT_PINS_PATH, the one shipped
    # with the package. Never read under raw_files_from=origin.
    backup_pins: str = None
    # This source's folder in the backup repo, which is its registry `name` (NOT the
    # config's file name: whoi-plankton.yaml is `whoi`). null -> the importer has no
    # backup and downloads from its publisher, whatever raw_files_from says short of
    # backup_only, which is then refused.
    backup_source: str = None

    # Copies of the source's archive that we keep ourselves, tried IN ORDER before
    # download_uris, each pinned by sha256 and size: [{url, sha256, size}, ...]. For a
    # source whose own host cannot be relied on (planktonset1.0's NCEI generator, KI-30),
    # this moves the upstream host off the critical path without giving up checks: a copy
    # whose bytes do not match the pin is refused, and the next route is tried.
    # download_uris stays the last resort. Parsed by parse_archive_mirrors() in
    # __post_init__; honoured only where SUPPORTS_ARCHIVE_MIRRORS is True, and refused on
    # any other importer rather than silently ignored.
    archive_mirrors: list = None

    # Fairdata (Etsin) sources publish through a package API rather than a stable direct
    # URL. Set fairdata_pid to resolve the download automatically; leave it null to use
    # the manual route. See resolve_fairdata_download_url.
    fairdata_pid: str = None
    # The Etsin proxy, NOT https://download.fairdata.fi — which this defaulted to until
    # the download pre-flight probed it on 2026-08-04 and got nginx's 404 HTML page for
    # every path. Since _download_and_extract passes this field explicitly, the wrong host
    # overrode the resolver's own (correct) default, so a sykezooscan2024 import raised
    # "Fairdata request status returned HTTP 404". Hence one constant for both: Etsin moved
    # the API from /api/download to /api/v3/download by 2026-12-13, and the two moved
    # together. tests/test_dataset_import_configs.py pins them equal.
    fairdata_api_base: str = FAIRDATA_API_BASE
    fairdata_poll_attempts: int = 60
    fairdata_poll_interval: int = 10

    # The four Tara Pacific sources have no archive at all: their SEANOE deposits publish
    # EcoTaxa TSV exports (metadata, no vignettes) and point at public EcoTaxa projects for
    # the images. These four fields configure that walk, and live here — on the base
    # dataclass — for the same reason the fairdata_* block does: only fields declared on
    # the dataclass reach an importer through `hydra.utils.instantiate`, and the concrete
    # subclasses are not themselves dataclasses.
    #
    # ecotaxa_projects: null -> tara_pacific_layout.SOURCES[SOURCE_NAME]["projects"].
    ecotaxa_projects: list[int] = None
    ecotaxa_window_size: int = 10_000
    ecotaxa_image_workers: int = 8
    # How many vignettes may stay unfetched after their retries before the import refuses
    # to finish. 0 = none: an incomplete import is a failure, not a smaller dataset. The
    # fetch is resumable, so the remedy for a transient outage is to re-run.
    ecotaxa_max_missing_images: int = 0
    # EcoTaxa gets its OWN timeouts rather than borrowing http_timeout, which is 3600 —
    # a value chosen for streaming multi-gigabyte archives (whoi's 36 GB) and 60x too long
    # for anything here.
    #
    # It matters because of what a timeout costs on this path. A vignette is a few kB and
    # latency-bound, and the walk is ~2.35M of them through 8 workers, so a hung connection
    # is not rare — it is certain, repeatedly. At 3600 each hang parked one of the 8 workers
    # for an hour (up to 5 retries x 3600 for a single image) with no progress and no error,
    # which is what a "stalled" EcoTaxa fetch actually was. The retry logic below it was
    # always sound; it simply could not run until the timeout fired.
    #
    # 60/120 are ecotaxa_client's own documented defaults, restored here: a vignette that
    # has not answered in 60s is not going to, and failing fast is what lets the retry
    # actually retry. The manifest gets 120 because each request returns 10,000 objects.
    ecotaxa_image_timeout: int = 60
    ecotaxa_manifest_timeout: int = 120

    cleanup_after_processing: Optional[bool] = False

    description: str = ""
    license: str = None
    citation_bibtex: str = None
    citation_apa: str = None
    source_url: str = None
    image_url: str = None
    paperswithcode_id: str = None
    arxiv_id: str = None

    def _validate(self):
        """Validate that Hub credentials/target are present when ``push_to_hub`` is set.

        Raises:
            ValueError: If ``push_to_hub`` is True but ``hf_token`` or
                ``hf_dataset_name`` is missing. A token that cleans to nothing (blanks and
                line ends only, see ``source_backup.clean_token``) is a missing one.
        """
        if self.push_to_hub:
            if not source_backup.clean_token(self.hf_token):
                raise ValueError("push_to_hub=True but hf_token is not set.")
            if not self.hf_dataset_name:
                raise ValueError("push_to_hub=True but hgfc_dataset_name is not set.")

    def __post_init__(self):
        """Validate config and derive the per-class raw/imagefolder paths.

        ``imagefolder_dir`` and ``raw_dir`` are namespaced by the lowercased subclass
        name so that distinct importers sharing a ``data_dir`` do not collide.
        """
        self._validate()
        self.data_dir = Path(self.data_dir)
        self.http_user_agent = self.http_user_agent or default_user_agent()
        self.archive_mirrors = parse_archive_mirrors(self.archive_mirrors)
        if self.archive_mirrors and not self.SUPPORTS_ARCHIVE_MIRRORS:
            # Refused, not ignored: the pre-flight would report a route this importer's
            # download never takes, which is the disagreement download_targets() exists
            # to prevent.
            raise ValueError(f"{type(self).__name__} does not download from archive_mirrors; remove them from its config")

        if self.raw_files_from not in source_backup.RAW_FILES_FROM:
            raise ValueError(
                f"raw_files_from must be one of {', '.join(source_backup.RAW_FILES_FROM)}; got {self.raw_files_from!r}"
            )
        # The source's slice of the pins, or None when no backup is IN USE: the one test
        # every method below makes. Under `origin` the pins file is not even opened, so a
        # build from the publishers cannot be stopped by a pins file it never needed.
        self.backup = None
        if self.backup_source and self.raw_files_from != "origin":
            self.backup = source_backup.source_backup(source_backup.load_backup_pins(self.backup_pins), self.backup_source)
        elif self.raw_files_from == "backup_only":
            raise ValueError(
                f"raw_files_from=backup_only, but {type(self).__name__} names no backup_source: there is nothing to "
                "take from the backup. Set backup_source to the source's folder in the backup repo, or "
                "raw_files_from=origin to download from the publisher."
            )
        # How fetch_from_backup(patient=True) waits for the Hub to come back; a test puts
        # its own callable here so that none of them sleeps.
        self.backup_wait = time.sleep
        # Directories whose superseded backup copies were already pruned by this importer.
        self._pruned_backup_dirs = set()
        self._refresh_explained = False
        # `is None`, not `or`: 0 and -1 are values a caller can mean (map_nested reads
        # -1), and `or` would silently turn both into cpu_count().
        if self.num_proc is None:
            self.num_proc = cpu_count()

        self.imagefolder_dir = self.data_dir / f"{self.__class__.__name__.lower()}_imagefolder"
        self.raw_dir = self.data_dir / f"{self.__class__.__name__.lower()}_raw_download"
        self.extracted_dirs = None
        self.download_manager = None
        self.hf_dataset = None

    def manual_download_paths(self) -> list[Path]:
        """The archives this importer expects to have been fetched by hand, if any."""
        declared = self.manual_download_local_file_names
        if not declared:
            return []
        if isinstance(declared, str):
            declared = [declared]
        return [Path(path) for path in declared]

    def missing_manual_downloads(self) -> list[Path]:
        """Declared manual archives that are not on disk yet.

        Cheap and side-effect free, so a caller can pre-flight a whole build and report
        every missing archive at once rather than discovering them one failed source at
        a time, hours apart.
        """
        return [path for path in self.manual_download_paths() if not path.exists()]

    def manual_download_instructions(self) -> str:
        """Human-readable instructions for obtaining this importer's manual archives."""
        missing = self.missing_manual_downloads()
        if not missing:
            return ""

        lines = [f"«{self.human_readable_name or self.hf_dataset_name}» needs {len(missing)} file(s) downloaded by hand:"]
        lines.extend(f"  - {path}" for path in missing)
        if self.manual_download_url:
            lines.append(f"Get them from: {self.manual_download_url}")
        elif self.source_url:
            lines.append(f"Start from the dataset page: {self.source_url}")
        if self.manual_download_notes:
            lines.append(self.manual_download_notes.strip())
        lines.append("Create the parent directory if needed, then re-run. Nothing else is required.")
        return "\n".join(lines)

    # --- Sidecar inputs: what the REDEFINE step needs on every run ---------------------
    #
    # Everything above concerns the archive: fetched once, extracted once, turned into an
    # imagefolder once, then reused. A source can also have inputs OUTSIDE that lifecycle
    # which the redefine step joins on EVERY run, imagefolder reused or not — FREPJ's
    # md5-pinned geodata tables and its committed site crosswalk. The three hooks below
    # let a source declare, check and obtain them so the pipeline and the pre-flight treat
    # them like any other download, without knowing the source by name. An archive-only
    # source keeps the defaults: nothing declared, nothing missing, nothing to obtain.

    def sidecar_targets(self) -> list[tuple[str, str]]:
        """Build-time inputs outside the archive lifecycle, as ``(kind, location)``.

        Same shape as :meth:`download_targets`, which appends them — and
        :meth:`probe_downloads` guarantees them even under a subclass that overrides
        ``download_targets`` without ``super()`` — so the pre-flight probes them like any
        other download. Three kinds are valid here: ``url`` for one
        :meth:`ensure_sidecars` fetches from its publisher, ``backup`` for one it takes
        from the Hub backup, and ``bundled`` for one that ships with the package.
        A ``backup`` target is built with :meth:`target_for` or :meth:`backup_target`,
        which is how the pre-flight learns what the file falls back to
        (:meth:`backup_fallback_targets`). ``[]`` for an archive-only source.
        """
        return []

    def missing_sidecars(self) -> list[Path]:
        """Sidecar files a real run would FETCH: not on disk, or on disk but failing their pin.

        Free — no network, no side effect. Not a failure: the run obtains them itself. The
        pre-flight uses this to know that a source will fetch even when its imagefolder is
        already built.
        """
        return []

    def ensure_sidecars(self) -> dict[str, Path]:
        """Obtain every sidecar target, verified — fetching only the misses.

        Returns ``{file name: path}``; raises with the exact remedy when it cannot. The one
        step that also runs when the imagefolder is reused: ``import_and_redefine_source``
        calls it before the imagefolder decision, and ``pz_planktonzilla`` calls it for every
        selected source before the first import. Default: nothing to obtain, ``{}``.
        """
        return {}

    def imagefolder_is_complete(self) -> bool:
        """Whether the imagefolder on disk holds EVERYTHING this source should import.

        The gate on rebuilding: :meth:`import_dataset` prepares the imagefolder when this
        is False, and ``generate_planktonzilla.import_and_redefine_source`` reuses it when
        it is True. Both used to test "is the directory non-empty?" inline, which this
        default reproduces exactly — for an archive-backed source the imagefolder is
        written in one pass out of an already-extracted archive, so non-empty and complete
        are the same answer.

        They are NOT the same answer for a source whose imagefolder is filled
        incrementally over hours, one network fetch per image, and can therefore be left
        genuinely half-built by an interruption
        (:class:`~planktonzilla.dataset_import.tara_pacific_importer.TaraPacificDatasetImporter`).
        There, "non-empty" would silently accept a fraction of the source as the whole of
        it — so it overrides this with a real count, and a partial imagefolder resumes
        instead of being published as if it were finished.

        "Holds at least one FILE" rather than the literal "directory is non-empty" the
        gates once tested inline: a preparation broken by an upstream layout change can
        leave an imagefolder of empty class dirs (WHOI's year wrapper did), and reusing
        that hollow tree crashes the loader with "Instruction \"train\" corresponds to
        no data!" on every later run. Any REAL imagefolder answers this from its first
        class folder's first entry, so the strengthening is free for them.
        """
        if is_dir_empty(self.imagefolder_dir):
            return False
        return any(path.is_file() for path in self.imagefolder_dir.rglob("*"))

    # --- The Hub backup -----------------------------------------------------------------
    #
    # ``self.backup`` is this source's slice of the pins, or None when no backup is in use
    # (``raw_files_from=origin``, or no ``backup_source``). With None every method below
    # leaves the importer exactly where it was before there was a backup: the same
    # targets, the same probes, the same single ``DownloadManager.download`` call.
    #
    # Nothing here remembers that the backup failed. ``source_backup`` does, for the whole
    # process and for a few minutes at a time, so that the second file of a source does
    # not wait for the refusal the first one got, and so that a build which started
    # without access picks the backup up once access is granted.

    @property
    def backup_dir(self) -> Path:
        """Where this importer keeps the files it took from the backup: ``raw_dir/backup``.

        A directory of its own, apart from the ``datasets`` download cache in ``raw_dir``
        and from a Fairdata package at ``raw_dir/<pid>.zip``. Those two hold what a
        PUBLISHER served, and ``pz_backup_sources`` copies them as such: a backup copy
        written there would be backed up from itself.
        """
        return self.raw_dir / "backup"

    def backup_entry_for(self, url: str) -> Optional[source_backup.BackupEntry]:
        """The pinned backup copy of the file the publisher serves at ``url``, or None.

        None when the pins hold no copy of it and when no backup is in use, so a caller
        asks one question instead of two.
        """
        return None if self.backup is None else self.backup.for_origin(url)

    def backup_target(self, entry: source_backup.BackupEntry) -> tuple[str, str]:
        """``entry`` as a :meth:`download_targets` item: ``("backup", <its address at the pinned revision>)``.

        For a subclass that lists a pinned file no publisher URL stands for (a Fairdata
        package, a manifest, a shard). :meth:`probe_downloads` finds the entry again by
        that address.
        """
        return ("backup", self.backup.url(entry))

    def target_for(self, url: str) -> tuple[str, str]:
        """The :meth:`download_targets` item for the file the publisher serves at ``url``.

        Its backup copy when one is pinned and a backup is in use, because that is the
        route a run takes; otherwise the URL, as always.
        """
        entry = self.backup_entry_for(url)
        return ("url", url) if entry is None else self.backup_target(entry)

    def backup_fallback_targets(self, entry: source_backup.BackupEntry) -> list[tuple[str, str]]:
        """Where a run obtains ``entry``'s file when the backup cannot serve it, as targets to probe.

        The pre-flight probes these INSTEAD of the backup copy when the backup is out of
        reach, so they must be what the download really falls back to, in its order. For
        a file the publisher serves at a URL that is the URL, preceded by
        ``archive_mirrors`` when the file is the source's archive: with a backup in use
        the mirrors are no targets of their own but the first fallbacks of that one file.

        A subclass whose pinned file has another origin says so here (a Fairdata PID, an
        EcoTaxa endpoint). ``[]`` means no probe can stand for the fallback, and
        :meth:`backup_fallback_note` then says what the run does.
        """
        if entry.route not in source_backup.URL_ROUTES:
            return []
        mirrors = self.archive_mirrors if entry.origin in _as_uri_list(self.download_uris) else []
        return [("mirror", mirror.url) for mirror in mirrors] + [("url", entry.origin)]

    def backup_fallback_note(self, entry: source_backup.BackupEntry) -> Optional[str]:
        """What a run does about ``entry`` when the backup cannot serve it and nothing can be probed instead.

        Asked only when :meth:`backup_fallback_targets` is empty. A clause that completes
        "unavailable - <reason>; ..." in the pre-flight report, for a fallback that is
        real but is not one request (a vignette at a time from a vault, say). None, the
        default, means there is no other route: the pre-flight then reports the file as
        failed, since a run could not obtain it.
        """
        return None

    def _say_not_pinned(self, what: str, instead: str, *, several: bool = False) -> None:
        """Say that something this import needs is not in the backup pins, and where it is taken from instead.

        At INFO, and not a warning: nothing went wrong, the backup never held the file.
        But a build that is thought to read the backup and reads a publisher for one of
        its files has to say so somewhere, or the only trace of it is a download nobody
        expected. Under ``raw_files_from=backup_only`` the same condition is an error,
        which the caller raises before it gets here.
        """
        logger.info(
            f"«{self.backup.source}»: {what} {'are' if several else 'is'} not in the backup pins "
            f"({self.backup.description}): taking {'them' if several else 'it'} from {instead}."
        )

    def _explain_refresh(self) -> None:
        """Say, once per importer, what ``force_download`` means for a pinned file.

        ``refresh=redownload`` exists to get rid of a raw file that may be stale or
        damaged. A pinned file cannot be either unnoticed: the copy on disk is hashed
        before every reuse and fetched again by itself when it is not the pinned file.
        So a forced download could only bring the same bytes again, 119 GB of them for
        the whole registry, and the flag keeps its meaning for what a publisher serves.
        """
        if self.force_download and not self._refresh_explained:
            self._refresh_explained = True
            logger.info(
                f"force_download is set, but the files «{self.backup.source}» takes from the backup "
                f"{self.backup.description} are identified by their checksum: a verified copy on disk is the file a "
                "new download would give, and is not fetched again. raw_files_from=origin re-imports from the "
                "publisher, and `pz_backup_sources update_pins=true` is what moves the pins."
            )

    def _try_backup(
        self, entry: source_backup.BackupEntry, *, directory=None, patient: bool = False
    ) -> tuple[Optional[Path], Optional[source_backup.BackupUnavailableError]]:
        """:meth:`fetch_from_backup`, also returning why the backup could not serve the file.

        ``(path, None)`` or ``(None, error)``: a caller that reports the failure again
        later (in the error of its own last resort) needs the reason, not only the fact.
        """
        directory = Path(directory) if directory is not None else self.backup_dir
        self._explain_refresh()
        if os.path.abspath(directory) not in self._pruned_backup_dirs:
            # Once per directory, before anything is fetched into it: new pins put a file
            # in a new directory, and nothing would ever look at the old one again.
            self._pruned_backup_dirs.add(os.path.abspath(directory))
            source_backup.prune_backup_copies(self.backup, directory)

        attempts = self.max_download_retries or 1
        tries = attempts if patient else 1
        for attempt in range(1, tries + 1):
            try:
                # NOT `except Exception`: a full disk and a programming error leave
                # fetch_backup_file as they are, and must leave here the same way. The
                # publisher's copy would not fit on that disk either, and a bug that read
                # as "the backup is unavailable" would become a silent, permanent fallback.
                path = source_backup.fetch_backup_file(
                    self.backup,
                    entry,
                    directory,
                    token=self.hf_token or None,
                    attempts=attempts,
                    show_progress=self.show_progress,
                )
                return path, None
            except source_backup.BackupUnavailableError as e:
                error = e
            # ``lasting``: the Hub client is in offline mode, which it reads once, when it is
            # imported. No wait inside this process ends that, so none is spent on it.
            if error.cause != source_backup.UNREACHABLE or error.lasting or attempt == tries:
                break
            # The Hub is asked again only once the outage is no longer remembered, and how
            # old the record is cannot be asked: the whole cool-down is the wait that is
            # sure to outlast it.
            wait = source_backup.UNREACHABLE_COOL_DOWN
            logger.warning(
                f"{error} Waiting {naturaldelta(wait)} before asking again (attempt {attempt + 1} of {tries}): what "
                "this file costs to obtain any other way is far more than the wait. Set raw_files_from=origin to "
                "skip the backup instead of waiting."
            )
            self.backup_wait(wait)

        if self.raw_files_from == "backup_only":
            raise RuntimeError(
                f"«{self.backup.source}»: {error} raw_files_from=backup_only forbids taking it from its publisher. "
                "Set raw_files_from=backup to let the publisher serve what the backup cannot, or "
                "raw_files_from=origin to skip the backup."
            ) from error
        if error.remembered:
            # The Hub was not asked: this is the answer another file got a moment ago, and
            # that one was a warning. Repeating it at that level for every file of a
            # source, in every run without access, would teach people to ignore it.
            logger.info(f"{error} Taking it from its publisher instead.")
        else:
            skip = " Set raw_files_from=origin to skip the backup." if error.cause == source_backup.ACCESS else ""
            logger.warning(f"{error} Taking it from its publisher instead.{skip}")
        return None, error

    def fetch_from_backup(self, entry: source_backup.BackupEntry, *, directory=None, patient: bool = False) -> Optional[Path]:
        """Fetch one pinned file of the backup, verified; None when the publisher has to serve it.

        The file lands under ``directory`` (default :attr:`backup_dir`) and is reused
        from there, with no request, for as long as it matches its pin. The path
        returned is absolute and spelled the same on every run, which is what keeps
        ``datasets`` from extracting an archive twice.

        ``force_download`` is deliberately not passed on (see :meth:`_explain_refresh`).

        Args:
            entry: The pinned file, from ``self.backup``.
            directory: Where to keep the copy, for a file that must outlive ``raw_dir``.
            patient: For a file whose fallback is ruinously expensive (a shard of
                300,000 vignettes, each one request to a vault). When the Hub could not
                be REACHED, wait until it is asked again and try once more, up to
                ``max_download_retries`` tries in all, before giving the file up. A
                refusal and a missing file are answers: nothing is waited for. Nor
                for a Hub client in offline mode, which no wait in this process ends.

        Returns:
            The local path; or None under ``raw_files_from=backup`` when the backup could
            not serve the file. That was logged, once: a WARNING with the reason when the
            Hub was asked, an INFO line when the answer is one it gave a moment ago.

        Raises:
            RuntimeError: Under ``raw_files_from=backup_only``, naming the source, the
                file, the reason and the remedy.
            OSError, TypeError: A full disk, an unwritable directory or a programming
                error, exactly as ``source_backup.fetch_backup_file`` raises them: they
                are not failures of the backup, and a publisher would not cure them.
        """
        return self._try_backup(entry, directory=directory, patient=patient)[0]

    def _publisher_copy_on_disk(self, url: str, entry: source_backup.BackupEntry, cache_dir) -> Optional[str]:
        """A download of ``url`` already in the ``datasets`` cache at ``cache_dir`` that IS the pinned file.

        An earlier run fetched it from the publisher, before the backup was the default
        or because the backup was out of reach. Matching the pin makes it the very file
        the backup holds, so it is used with or without ``force_download``: fetching
        100 GB again to get the same bytes would be pure cost, and so would extracting
        them again, since ``datasets`` keys an extraction on the archive's path.

        A blob that does not match is left alone. It is the publisher's cache, not ours
        to repair, and the backup is asked next.
        """
        for blob in cached_blobs(Path(cache_dir), url):
            if source_backup.pin_problem(blob, entry) is None:
                self._explain_refresh()
                logger.info(
                    f"The copy of «{entry.path}» that was downloaded from its publisher to {blob} matches the backup "
                    "pin: using it."
                )
                # abspath, never resolve(): the spelling DownloadManager.download returned
                # for this blob when it fetched it, which is the one its extraction is
                # keyed on.
                return os.path.abspath(blob)
        return None

    def fetch_uris(self, uris, download_manager, *, cache_dir=None, backup_dir=None):
        """Local paths of the files the publisher serves at ``uris``, each from the backup where it is pinned.

        The one place a publisher URL becomes a local file. Without a backup in use that
        is ``download_manager.download(uris)`` and nothing else. With one, each URL is
        settled in this order:

          1. no pinned copy: the publisher's (an error under ``backup_only``, raised
             before anything is fetched);
          2. a copy the publisher served to an earlier run, still in ``cache_dir`` and
             matching the pin (:meth:`_publisher_copy_on_disk`);
          3. the backup (:meth:`fetch_from_backup`);
          4. the publisher, after the warning that says why. What it serves is compared
             with the pin, and a difference is reported, never refused: the publisher is
             entitled to a new version, and the user should hear of it.

        Whatever is left for the publisher goes to ``download_manager`` in ONE call, in
        the original order, so its batching behaves as it always has; when nothing came
        from elsewhere that call is the very one made without a backup.

        Args:
            uris: A URL or a list of URLs.
            download_manager: The ``DownloadManager`` that fetches from the publisher.
            cache_dir: That manager's cache directory; default ``raw_dir``.
            backup_dir: Where backup copies go; default :attr:`backup_dir`.

        Returns:
            The paths in the structure ``uris`` has: a bare string for a bare string, a
            list in the same order for a list. ``DownloadManager.extract`` mirrors that
            structure in turn, and nearly every ``_prepare_imagefolder`` depends on it.
        """
        if self.backup is None:
            return download_manager.download(uris)

        single = isinstance(uris, str)
        wanted = [uris] if single else list(uris)
        entries = [self.backup_entry_for(uri) for uri in wanted]

        unpinned = [uri for uri, entry in zip(wanted, entries) if entry is None]
        if unpinned and self.raw_files_from == "backup_only":
            raise RuntimeError(
                f"«{self.backup.source}»: {', '.join(unpinned)} {'is' if len(unpinned) == 1 else 'are'} not in the "
                f"backup pins ({self.backup.description}), and raw_files_from=backup_only forbids taking "
                f"{'it' if len(unpinned) == 1 else 'them'} from the publisher. Set raw_files_from=backup to download "
                "what the backup does not hold, or raw_files_from=origin to skip the backup."
            )
        if unpinned:
            self._say_not_pinned(", ".join(unpinned), "the publisher", several=len(unpinned) > 1)

        cache_dir = self.raw_dir if cache_dir is None else cache_dir
        paths = [None] * len(wanted)
        for index, (uri, entry) in enumerate(zip(wanted, entries)):
            if entry is None:
                continue
            path = self._publisher_copy_on_disk(uri, entry, cache_dir)
            if path is None:
                path = self.fetch_from_backup(entry, directory=backup_dir)
            # A str like the ones the DownloadManager returns, so a list that mixes the
            # two routes holds one type.
            paths[index] = None if path is None else str(path)

        left = [index for index, path in enumerate(paths) if path is None]
        if left:
            if len(left) == len(wanted):
                fetched = download_manager.download(uris)
                fetched = [fetched] if single else list(fetched)
            else:
                fetched = list(download_manager.download([wanted[index] for index in left]))
            for index, path in zip(left, fetched):
                paths[index] = path
                if entries[index] is not None:
                    self._compare_with_pin(path, entries[index])
        return paths[0] if single else paths

    def _compare_with_pin(self, path, entry: source_backup.BackupEntry) -> None:
        """Warn when the file a publisher just served is not the one the backup holds."""
        try:
            problem = source_backup.pin_problem(path, entry)
        except OSError:
            # Nothing to compare: whatever is wrong with that path is extract()'s to report.
            return
        if problem is not None:
            logger.warning(
                f"The publisher now serves a file that is not the one the backup holds as «{entry.path}»: {problem}. "
                "The import goes on with the publisher's file; an imagefolder built from it may differ from one built "
                "from the backup."
            )

    def download_targets(self) -> list[tuple[str, str]]:
        """What a real import of this source would have to obtain, as ``(kind, location)``.

        The pre-flight counterpart of :meth:`_download_and_extract`, and it MIRRORS that
        method's precedence deliberately: a hand-downloaded archive shadows
        ``download_uris`` there, so it must shadow it here too, or the report describes a
        download the run would never perform.

        An empty list means the source declares no way to get its data — the same
        condition ``_download_and_extract`` raises on, surfaced before anything is
        fetched instead of at the source's turn in a multi-hour build.

        Subclasses that override ``_download_and_extract`` override this in step:
        :class:`LenslessDatasetImporter` (bundled zip) and
        :class:`FairdataPackagedDatasetImporter` (Fairdata — ``sykezooscan2024``,
        ``daplankton``). A source with a SECOND
        download outside the lifecycle — :class:`GlobalUVP5NetDatasetImporter`'s objects
        metadata, fetched from ``_prepare_imagefolder`` — adds it here as well, since a
        build stops just as dead on that one. A source with inputs it needs on EVERY run,
        imagefolder reused or not, declares them in :meth:`sidecar_targets` instead; they
        are appended here, so a hand-downloaded archive shadows the URL but never them.

        ``archive_mirrors`` come first, as ``("mirror", url)``, because the download tries
        them first. They are ALTERNATIVES to ``download_uris``, not extra files, and
        :meth:`probe_downloads` judges them that way.

        With a backup in use, a URL whose file is pinned is listed ONCE, as
        ``("backup", <its address in the backup>)``: the route the run takes. Its
        publisher URL is not listed beside it, and neither are the mirrors. They are that
        file's fallbacks (:meth:`backup_fallback_targets`), probed only when the backup
        cannot serve it: listed as targets they would be probed, counted towards the disk
        estimate and allowed to block a run that never asks them. A URL with no pinned
        copy stays a ``url`` target. A copy already on disk is not looked for: the
        pre-flight hashes no archive, as it has never consulted the download cache.

        Sidecar targets are appended as the subclass declares them, whatever their kind:
        only the subclass knows which route its ``ensure_sidecars`` takes.
        """
        if self.manual_download_local_file_names:
            return [("file", str(path)) for path in self.manual_download_paths()] + self.sidecar_targets()

        archives = [self.target_for(uri) for uri in _as_uri_list(self.download_uris)]
        mirrors = [("mirror", mirror.url) for mirror in self.archive_mirrors]
        if self.raw_files_from == "backup_only" or any(kind == "backup" for kind, _ in archives):
            mirrors = []
        return mirrors + archives + self.sidecar_targets()

    def probe_downloads(self, *, timeout: int = 30, session=None) -> list[ProbeResult]:
        """Check every :meth:`download_targets` entry without downloading anything.

        Side-effect free and safe to run against the live services: URLs are probed with
        HEAD (falling back to a one-byte ranged GET), files are stat-ed, and the Fairdata
        API is only READ. Never raises for a network failure — each target's verdict is
        returned so one dead host does not hide the state of the other sources.

        Every target is probed AS the download identifies itself (:attr:`http_user_agent`),
        since these hosts answer differently by User-Agent: whoi's drops python-requests',
        and Fairdata's answers it with a 403. The probe's value is that it mirrors the real
        run, and ``resolve_fairdata_download_url`` sends this identity too.

        A ``backup`` target is asked about on the Hub (one metadata request, which also
        confirms the checksum), and reported for what a run would then do, see
        :meth:`_probe_with_backup`.
        """
        targets = self.download_targets()
        # Guaranteed here, not only in download_targets(): a subclass that overrides that
        # method without calling super() (Lensless; the Fairdata base on its PID branch) would otherwise drop the
        # sidecar targets it later declares, and the pre-flight would never probe them.
        targets += [target for target in self.sidecar_targets() if target not in targets]

        if not targets:
            return [
                ProbeResult(
                    kind="none",
                    location=self.human_readable_name or self.hf_dataset_name or type(self).__name__,
                    ok=False,
                    detail=(
                        "nothing to fetch: neither download_uris nor manual_download_local_file_names is set, "
                        "so a real run would stop here"
                    ),
                )
            ]

        if any(kind == "backup" for kind, _ in targets):
            results = self._probe_with_backup(targets, timeout=timeout, session=session)
        else:
            results = self._settle_alternatives(
                [self._probe_target(kind, location, timeout=timeout, session=session) for kind, location in targets]
            )
        probed = {location for _, location in targets}
        return results + self._probe_metadata_urls(probed, timeout=timeout, session=session)

    def _probe_metadata_urls(self, probed: set, *, timeout: int, session) -> list[ProbeResult]:
        """Probe the :attr:`metadata_urls` that are not already among the download targets.

        Reported as kind ``metadata``, without a size: they are not extracted and do not
        enter the disk estimate. ``raw_files_from`` does not apply to them. With a current
        metadata table on disk a run does not ask for them, so a failure is then a
        warning; not so under ``force_download``, which extracts again.
        """
        results, pinned = [], []
        # Some of these are generated per request: WHOI's export takes about 25 s to send its
        # first byte, too close to the default check_timeout of 30 s.
        timeout = max(timeout, METADATA_PROBE_TIMEOUT)
        for url in self.metadata_urls:
            if url in probed:
                continue
            entry = self.backup_entry_for(url)
            if entry is not None:
                pinned.append(self.backup_target(entry))  # a run reads the backup's copy, so that is probed
                continue
            result = probe_url(url, timeout=timeout, session=session, user_agent=self.http_user_agent)
            warning = None  # what probe_url warns about concerns the download of an archive
            if not result.ok and not self.force_download and self.metadata_table_is_current():
                warning = f"{result.detail} (the metadata table already on disk is reused)"
            results.append(replace(result, kind="metadata", size=None, ok=result.ok or warning is not None, warning=warning))
        # Those already among the download targets were probed there.
        pinned = [target for target in [*pinned, *self._backup_only_metadata_targets()] if target[1] not in probed]
        if pinned:
            results.extend(
                # A line about the backup stays one: the report says an outage of it once, by its kind.
                replace(result, size=None, kind=result.kind if result.kind == "backup" else "metadata")
                for result in self._probe_with_backup(pinned, timeout=timeout, session=session)
            )
        return results

    def _backup_only_metadata_targets(self) -> list[tuple[str, str]]:
        """Backup copies of metadata files that no publisher URL in :attr:`metadata_urls` stands for."""
        return []

    def _probe_target(self, kind: str, location: str, *, timeout: int, session) -> ProbeResult:
        """Probe one target that is not a backup copy: a URL, a mirror, a Fairdata PID or a local file."""
        if self.raw_files_from == "backup_only" and kind in ("url", "mirror", "fairdata"):
            # Not probed: the run refuses this file whatever its publisher answers, and
            # a pre-flight that called it reachable would be promising a run that stops.
            return ProbeResult(
                kind=kind,
                location=location,
                ok=False,
                detail="not in the backup pins; raw_files_from=backup_only forbids taking it from the publisher",
            )
        if kind == "url":
            return probe_url(location, timeout=timeout, session=session, user_agent=self.http_user_agent)
        if kind == "mirror":
            mirrors = {mirror.url: mirror for mirror in self.archive_mirrors}
            return probe_archive_mirror(mirrors[location], timeout=timeout, session=session, user_agent=self.http_user_agent)
        if kind == "fairdata":
            return probe_fairdata_package(
                location,
                api_base=self.fairdata_api_base,
                timeout=timeout,
                session=session,
                user_agent=self.http_user_agent,
            )
        return probe_local_file(location, kind=kind)

    def _probe_with_backup(self, targets: list[tuple[str, str]], *, timeout: int, session) -> list[ProbeResult]:
        """Probe ``targets`` when some of them are backup copies, reporting what a run would really do.

        A backup copy the Hub confirms is one good line, with the pinned size. One it
        does not confirm is reported by the KIND of failure, because the run reacts to
        the two kinds differently:

        * The repo as a whole is out of reach: no access to the gated repo (the normal
          state of anyone outside the project), the Hub unreachable, offline mode. The
          Hub is asked ONCE: no other backup copy is asked about, since the answer would
          be the same. The result is one line for the backup, a warning and not a
          failure, followed by the probes of what the run uses instead, i.e. every
          backup target's fallbacks in the targets' order. A fallback that fails blocks
          as it would without a backup. Under ``backup_only`` there is no fallback, and
          every backup target is reported failed, with no further request.
        * This one file is not what the pin says (absent at the revision, another size or
          checksum). Its fallbacks are probed and follow its line. When they are fine,
          the backup line turns into a warning; when they fail too, every failure stays
          as it was. Under ``backup_only`` the line simply stays failed.

        A file whose fallback no probe can stand for (:meth:`backup_fallback_targets`
        gives ``[]``) is reported with the importer's :meth:`backup_fallback_note`, or
        as failed when there is none.
        """
        entries = {} if self.backup is None else {self.backup.url(entry): entry for entry in self.backup.entries}
        backup_only = self.raw_files_from == "backup_only"

        verdicts, outage = {}, None
        for kind, location in targets:
            if kind != "backup" or location not in entries or location in verdicts:
                continue
            verdict = source_backup.probe_backup_file(
                self.backup, entries[location], token=self.hf_token or None, timeout=timeout
            )
            if verdict.whole_backup:
                outage = verdict
                break
            verdicts[location] = verdict

        results: list[ProbeResult] = []
        probed: dict[tuple[str, str], int] = {}
        # (index of a backup line that failed, indices of the probes of its fallbacks):
        # judged once the alternatives among them are settled.
        pending: list[tuple[int, list[int]]] = []

        def probe(batch) -> list[int]:
            """Probe each target of ``batch`` once per report; the indices of their results."""
            for target in batch:
                if target not in probed:
                    results.append(self._probe_target(*target, timeout=timeout, session=session))
                    probed[target] = len(results) - 1
            return [probed[target] for target in batch]

        if outage is not None and not backup_only:
            results.append(
                ProbeResult(
                    kind="backup",
                    # The repo, not a file of it: the same line for every source of a
                    # build, so a report can say it once.
                    location=f"https://huggingface.co/datasets/{self.backup.repo_id}",
                    ok=True,
                    detail=outage.detail,
                    warning=(
                        f"unavailable - {outage.detail}; a real run takes this source's files from their publisher(s) instead"
                    ),
                )
            )

        for kind, location in targets:
            if kind != "backup":
                probe([(kind, location)])
                continue
            entry = entries.get(location)
            if entry is None:
                results.append(
                    ProbeResult(kind="backup", location=location, ok=False, detail="no file of this source's backup pins")
                )
                continue
            verdict = outage or verdicts[location]
            if verdict.ok:
                results.append(ProbeResult(kind="backup", location=location, ok=True, detail=verdict.detail, size=entry.size))
                continue
            failed = ProbeResult(kind="backup", location=location, ok=False, detail=verdict.detail)
            if backup_only:
                results.append(failed)
                continue
            fallbacks = self.backup_fallback_targets(entry)
            note = None if fallbacks else self.backup_fallback_note(entry)
            if outage is not None:
                # The line for the backup as a whole stands for this file too, unless the
                # run has no other way to obtain it.
                if fallbacks:
                    probe(fallbacks)
                elif note is None:
                    results.append(failed)
            elif fallbacks:
                results.append(failed)
                pending.append((len(results) - 1, probe(fallbacks)))
            elif note is None:
                results.append(failed)
            else:
                results.append(replace(failed, ok=True, warning=f"unavailable - {verdict.detail}; {note}"))

        results = self._settle_alternatives(results)
        for line, fallbacks in pending:
            if all(results[index].ok for index in fallbacks):
                results[line] = replace(
                    results[line],
                    ok=True,
                    warning=f"unavailable - {results[line].detail}; a real run takes this file from its publisher instead",
                )
        return results

    def _settle_alternatives(self, results: list[ProbeResult]) -> list[ProbeResult]:
        """Judge ``archive_mirrors`` and ``download_uris`` as alternatives, as the download does.

        The download takes the FIRST route that works: each mirror in order, then
        ``download_uris`` (all of it). So a source is blocked only when every route is,
        and the pre-flight must not report the upstream host's outage as a blocking
        failure while a pinned mirror serves the archive, nor the reverse.

        Routes before the one a run would take failed, and routes after it would not be
        touched. Both are turned into warnings with no size, so they neither block nor
        inflate the disk estimate; a route after the chosen one that is fine is not
        mentioned at all. When no route works, every failure stays as it was.
        """
        if not any(result.kind == "mirror" for result in results):
            return results

        upstream = set(_as_uri_list(self.download_uris))
        routes = [[index] for index, result in enumerate(results) if result.kind == "mirror"]
        upstream_route = [index for index, result in enumerate(results) if result.kind == "url" and result.location in upstream]
        if upstream_route:
            routes.append(upstream_route)

        chosen = next((route for route in routes if all(results[index].ok for index in route)), None)
        if chosen is None:
            return results

        taken = results[chosen[0]].location if len(chosen) == 1 else "download_uris"
        settled = list(results)
        before = True
        for route in routes:
            if route is chosen:
                before = False
                continue
            for index in route:
                result = results[index]
                if before:
                    warning = f"failed — {result.detail}; a real run moves on to {taken}"
                elif not result.ok:
                    warning = f"unreachable — {result.detail}; only needed if {taken} fails"
                else:
                    warning = None
                settled[index] = replace(result, ok=True, size=None, warning=warning)
        return settled

    def storage_options(self) -> dict:
        """fsspec/aiohttp options shared by every download this importer makes.

        The ``headers`` entry is the only route a User-Agent has into the real download:
        ``datasets`` builds one in ``get_from_cache`` and then calls
        ``fsspec_head``/``fsspec_get`` WITHOUT it (verified in datasets 5.0), so setting
        ``DownloadConfig.user_agent`` would change nothing on the wire. Going through
        ``client_kwargs`` also means the pre-flight and the download agree, because both
        read :attr:`http_user_agent`.
        """
        return {
            "client_kwargs": {
                "timeout": aiohttp.ClientTimeout(total=self.http_timeout),
                "headers": {"User-Agent": self.http_user_agent},
            }
        }

    def _downloadable_uris(self):
        """``download_uris`` in the shape ``DownloadManager.download`` actually accepts.

        Hydra hands a YAML list over as an OmegaConf ``ListConfig``, which is NOT a
        ``list`` subclass. ``datasets.map_nested`` dispatches on ``isinstance(x, list)``,
        so a ListConfig misses every sequence branch and lands in the singleton one: the
        whole container is then stringified to ``"['https://a', 'https://b']"``, a value
        with no URL scheme, which ``_download_single`` takes for a relative path and
        joins onto ``base_path``. The download therefore fails without ever naming a URL.

        This is the same normalisation ``probe_downloads`` has always applied via
        :func:`_as_uri_list`, which is precisely why the pre-flight could report all nine
        whoi archives reachable while the real import crashed on them: the two paths
        disagreed about what ``download_uris`` is. They now share one answer.

        The bare-string case is passed through UNCHANGED rather than wrapped in a list.
        ``DownloadManager.extract`` mirrors the structure it is given, so wrapping would
        make ``extracted_dirs`` a one-element list and break the
        ``Path(self.extracted_dirs)`` that opens nearly every ``_prepare_imagefolder``.
        Only :class:`WHOIPlanktonDatasetImporter` iterates it — and whoi is also the only
        source declaring a list.
        """
        if isinstance(self.download_uris, str):
            return self.download_uris
        return _as_uri_list(self.download_uris)

    def _fetch_archive_verified(
        self,
        url: str,
        target: Path,
        *,
        attempts: int = 3,
        sha256: Optional[str] = None,
        size: Optional[int] = None,
    ) -> Path:
        """Download one archive to ``target`` ourselves, verifying it before accepting it.

        For hosts the ordinary ``DownloadManager`` path handles badly. It differs from
        that path in three ways that matter on a hostile endpoint:

        - **One request per attempt.** ``datasets`` calls ``fsspec_head`` and then
          ``fsspec_get``, and ``HTTPFileSystem._info`` itself falls back from HEAD to a
          full GET whose body it abandons when no size is disclosed. Against an
          ON-DEMAND archive generator that means asking the server to build the whole
          tarball two or three times per attempt and throwing all but one away — the
          same trap ``_fetch_single_use`` documents for Fairdata.
        - **Truncation is detected.** A ``.gz`` body is fed to a decompressor as it
          arrives, so a stream that stops early is caught by the gzip framing itself
          (``decompressor.eof`` is False) even when the server discloses no
          ``Content-Length`` to compare against. This costs one pass over data already
          in memory, no extra I/O. Without it a short-but-cleanly-framed body is
          promoted to a complete cache entry and surfaces hours later as a corrupt
          extraction or a silently short dataset.
        - **Retries actually happen.** ``max_download_retries`` is inert (see
          ``_download_and_extract``), so the loop lives here.

        Written to a ``.part`` and renamed only once verified, so ``target.exists()``
        always means a complete, well-framed archive that a later run may reuse.

        With ``sha256`` and ``size`` (an :class:`ArchiveMirror`'s pins) the archive must
        also be exactly the pinned bytes. A declared ``Content-Length`` other than
        ``size`` is refused before the body is read, and a body that runs past ``size``
        is cut off there. Neither is retried, and nor is a wrong checksum: the server
        answered in full with a different file, and would again. A body SHORT of ``size``
        is a truncated transfer and is retried as usual. An archive already at
        ``target`` is reused only if it still matches both pins.

        Args:
            url: Archive to fetch.
            target: Final path; its parent is created.
            attempts: Total tries before giving up, with linear backoff between them.
            sha256: Hex digest the archive must have, or None to skip the check.
            size: Byte count the archive must have, or None to skip the check.

        Returns:
            ``target``.

        Raises:
            RuntimeError: If every attempt failed or the bytes are not the pinned ones,
                naming the last reason.
        """
        target.parent.mkdir(parents=True, exist_ok=True)

        if target.exists() and not self.force_download:
            mismatch = _pin_mismatch(target, sha256=sha256, size=size)
            if mismatch is None:
                logger.info(f"Reusing the archive already at {target} (force_download=True to re-fetch).")
                return target
            logger.warning(f"Not reusing {target}: {mismatch}. Fetching it again.")

        partial = target.with_suffix(target.suffix + ".part")
        checks_gzip = "".join(target.suffixes[-2:]).endswith((".gz", ".tgz"))
        last, made = None, 0

        for attempt in range(1, attempts + 1):
            made = attempt
            partial.unlink(missing_ok=True)
            # NOT a resume: an endpoint that ignores Range restarts at byte 0 regardless,
            # so keeping the partial would only risk splicing two different bodies.
            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS) if checks_gzip else None
            hasher = hashlib.sha256() if sha256 else None
            written = 0
            try:
                with requests.get(
                    url,
                    stream=True,
                    timeout=self.http_timeout,
                    headers={"User-Agent": self.http_user_agent},
                ) as response:
                    response.raise_for_status()
                    declared = int(response.headers.get("Content-Length") or 0)
                    if size and declared and declared != size:
                        raise ArchivePinMismatchError(f"the server declares {declared} bytes, the pin says {size}")
                    with (
                        open(partial, "wb") as handle,
                        tqdm(
                            total=declared or None,
                            unit="B",
                            unit_scale=True,
                            desc=f"{target.name} (try {attempt}/{attempts})",
                            disable=not self.show_progress,
                            leave=False,
                        ) as progress,
                    ):
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            handle.write(chunk)
                            written += len(chunk)
                            progress.update(len(chunk))
                            if size and written > size:
                                raise ArchivePinMismatchError(f"the body runs past the pinned {size} bytes")
                            if hasher is not None:
                                hasher.update(chunk)
                            if decompressor is not None:
                                decompressor.decompress(chunk, 1)
                                decompressor.flush()

                if declared and written != declared:
                    raise RuntimeError(f"stopped at {naturalsize(written)} of {naturalsize(declared)}")
                if size and written != size:
                    raise RuntimeError(f"stopped at {written} of the pinned {size} bytes")
                if not written:
                    raise RuntimeError("the server sent an empty body")
                if decompressor is not None and not decompressor.eof:
                    # The gzip member never terminated: the transfer stopped mid-stream.
                    # This is the ONLY truncation signal available when the server sends
                    # no Content-Length, which is exactly when it is needed.
                    raise RuntimeError(
                        f"the gzip stream is unterminated after {naturalsize(written)} — the download was cut short"
                    )
                if hasher is not None and hasher.hexdigest() != sha256:
                    raise ArchivePinMismatchError(f"sha256 {hasher.hexdigest()} is not the pinned {sha256}")

                partial.replace(target)
                verified = "checksum and framing" if hasher is not None else "archive framing"
                logger.info(f"Downloaded {target.name} ({naturalsize(written)}), {verified} verified.")
                return target

            except ArchivePinMismatchError as e:
                last = f"{type(e).__name__}: {e} (not retried: the server would send the same bytes again)"
                logger.warning(f"Attempt {attempt}/{attempts} for {url} failed — {last}")
                partial.unlink(missing_ok=True)
                break
            except (requests.RequestException, zlib.error, RuntimeError, OSError) as e:
                last = f"{type(e).__name__}: {e}"
                logger.warning(f"Attempt {attempt}/{attempts} for {url} failed — {last}")
                partial.unlink(missing_ok=True)
                if attempt < attempts:
                    time.sleep(5 * attempt)

        # NOT manual_download_instructions(): that speaks only when a manual archive is
        # already CONFIGURED and missing from disk, so on a source still using its normal
        # URL it returns "" — silent at exactly the moment the fallback is worth knowing.
        hint = ""
        if self.manual_download_url:
            hint = f"\nA copy can be obtained by hand from: {self.manual_download_url}"
            if self.manual_download_notes:
                hint += f"\n{self.manual_download_notes.strip()}"
            hint += "\nThen re-run with dataset_import.manual_download_local_file_names=<path to the archive>."

        raise RuntimeError(
            f"Could not download «{self.human_readable_name or self.hf_dataset_name}» from {url} after "
            f"{made} attempt{'s' if made != 1 else ''}. Last failure: {last}.{hint}"
        )

    def _fetch_from_mirrors(self) -> tuple[Optional[Path], list[str]]:
        """Fetch the archive from the first ``archive_mirrors`` entry that serves the pinned bytes.

        Each copy lands at ``raw_dir/mirror/<sha256 prefix>/<file name>``. The checksum
        is in the path because ``datasets`` keys its extraction cache on the archive's
        path alone and reuses any non-empty extraction it finds there: a new pin at the
        old path would be extracted from the OLD archive's leftovers.

        Returns:
            ``(path, failures)``: the verified archive, or None when every mirror failed
            (or none is configured), and one line per mirror that failed, for the error
            a caller raises if its last resort fails too.
        """
        failures = []
        for mirror in self.archive_mirrors:
            target = self.raw_dir / "mirror" / mirror.sha256[:16] / mirror.filename
            try:
                return self._fetch_archive_verified(mirror.url, target, sha256=mirror.sha256, size=mirror.size), failures
            except RuntimeError as e:
                # The first line only: the rest is the manual-download hint, which belongs
                # to the final error, once, and not to every route on the way to it.
                failures.append(str(e).splitlines()[0])
                logger.warning(f"Mirror {mirror.url} failed, trying the next route: {failures[-1]}")
        return None, failures

    def _download_and_extract(self):
        """Download ``download_uris`` (or use manual files) and extract them.

        Builds an aiohttp-backed ``DownloadManager`` honoring the download config
        fields (force/resume, retries, timeout, num_proc). When
        ``manual_download_local_file_names`` is set, those archives are used in place
        of fetching ``download_uris``. Sets ``self.download_manager`` and
        ``self.extracted_dirs`` as a side effect.

        With a backup in use each URL's file comes from the backup where it is pinned,
        and from that ``DownloadManager`` otherwise (:meth:`fetch_uris`). Whatever the
        route, ``extract`` is handed ABSOLUTE paths spelled with ``os.path.abspath``:
        ``datasets`` joins a relative path onto ``base_path`` (so ``data_dir=data/x``
        would be looked for under ``data/x/.../data/x/...``), and it keys an extraction
        on the archive's path with symlinks unresolved, so another spelling of the same
        file extracts it a second time.
        """
        self.download_manager = DownloadManager(
            # str, not the Path: datasets joins this with anything it takes for a
            # relative path, and its is_remote_url() calls urlparse() on the result.
            # urlparse rejects a PosixPath with "'PosixPath' object has no attribute
            # 'decode'", which names neither the URL nor this argument. A str turns the
            # same mistake into a legible "Local file <path> doesn't exist".
            base_path=str(self.raw_dir),
            data_dir=self.raw_dir,
            download_config=DownloadConfig(
                cache_dir=self.raw_dir,
                force_download=self.force_download,
                # INERT against datasets 5.0.1 — passed for forward compatibility only, so
                # read neither as a guarantee of resume nor of retry. Verified 2026-08-27
                # against the installed package: `resume_download` appears exactly twice in
                # all of datasets (download/download_config.py:20 docstring, :56 field) and
                # nothing reads it, while the only `max_retries` reads
                # (utils/file_utils.py:838, :972) take config.STREAMING_*_MAX_RETRIES —
                # module constants on the streaming xopen path, not this field on the
                # DownloadManager.download path.
                #
                # This matters because it is why planktonset1.0 was misdiagnosed for so
                # long: its NCEI endpoint needs ~22s to emit a first byte, then streams a
                # multi-GB archive at ~0.6 MB/s while IGNORING Range (a ranged GET answers
                # 200, not 206) and disclosing no Content-Length. The config promised a
                # resumable, five-times-retried download; in reality every attempt restarts
                # at byte 0 and none is retried, so the leftover `.incomplete` is not
                # progress. A source that needs real resume must implement it itself — see
                # _fetch_single_use for the in-house pattern.
                resume_download=self.resume_download,
                max_retries=self.max_download_retries,
                # 1, NOT self.num_proc — for downloads only. self.num_proc still drives
                # the CPU-bound work (imagefolder preparation, the Hub push).
                #
                # datasets' map_nested spawns a multiprocessing Pool once num_proc > 1
                # and there are >= 2 URLs (parallel_min_length defaults to 2), and that
                # pool breaks downloads twice over:
                #
                #   - it fails. whoi's nine archives fetched by 12 processes from
                #     darchive.mblwhoilibrary.org — a host this project already sends a
                #     custom User-Agent to because it refuses library clients — died
                #     partway through. The same nine with num_proc=1 downloaded AND
                #     extracted completely, 36 GB, verified 2026-08-06.
                #   - it hides why. A worker's exception must be pickled back to the
                #     parent, and aiohttp errors carry their response headers as a
                #     CIMultiDictProxy, which has no pickle support. Pool then raises
                #     "MaybeEncodingError: can't pickle CIMultiDictProxy" INSTEAD of the
                #     real failure, discarding the status code, URL and reason — so
                #     every HTTP error arrives as the same unreadable message.
                #
                # Concurrency is not lost where it pays: _download_batched thread-maps
                # any batch of >= 16 files, in-process, so a many-URL source still
                # downloads concurrently — with no process boundary for an exception to
                # die at. whoi is the only source with more than one URL today.
                num_proc=1,
                disable_tqdm=not self.show_progress,
                storage_options=self.storage_options(),
            ),
        )
        if self.manual_download_local_file_names:
            # Checked here rather than left to extract(), which fails on a missing path
            # with an error that names neither the file wanted nor where to get it.
            missing = self.missing_manual_downloads()
            if missing:
                raise FileNotFoundError(self.manual_download_instructions())

            logger.info(f"Using manually downloaded file {self.manual_download_local_file_names}.")
            # A plain str or list of absolute paths: Hydra hands a ListConfig, which extract()
            # would take for one path, and it resolves a relative one against raw_dir.
            declared = [os.path.abspath(path) for path in self.manual_download_paths()]
            downloaded_paths = declared[0] if isinstance(self.manual_download_local_file_names, (str, Path)) else declared
        else:
            if not self.download_uris:
                raise ValueError(
                    f"«{self.human_readable_name or self.hf_dataset_name}» has neither download_uris nor "
                    f"manual_download_local_file_names set, so there is nothing to fetch. Give it a download URL, "
                    f"or point manual_download_local_file_names at an archive you downloaded yourself"
                    + (f" from {self.source_url}." if self.source_url else ".")
                )

            logger.info(f"Downloading files to {self.raw_dir}.")
            downloaded_paths = self.fetch_uris(self._downloadable_uris(), self.download_manager)

        logger.info("Extracting file(s).")
        self.extracted_dirs = self.download_manager.extract(downloaded_paths)

    def _prepare_imagefolder(self):
        """Normalize this source's extracted layout into an imagefolder (subclass hook).

        Concrete importers must override this to move/copy ``self.extracted_dirs`` into
        ``self.imagefolder_dir`` as ``<split>/<class>/*`` (or ``<class>/*`` when the
        source has no splits).

        Raises:
            NotImplementedError: Always, on the abstract base.
        """
        raise NotImplementedError()

    def update_dataset_metadata(self):
        """Render and push the dataset card for the already-published Hub dataset.

        Loads the existing card, refreshes metadata (description, citations, license,
        per-split label histogram, and train-split RGB mean/std), renders it through
        ``DATACARD_TEMPLATE``, and pushes the new card to the Hub. Loads the dataset
        from the Hub if not already cached on ``self.hf_dataset``. Side effects:
        network reads (card + dataset) and a Hub card push.
        """
        logger.info(f"Updating «{self.hf_org_name}/{self.hf_dataset_name}» card metadata.")
        card = DatasetCard.load(self.hf_org_name + "/" + self.hf_dataset_name)

        card.data.dataset_info["description"] = self.description
        card.data.dataset_info["dataset_name"] = self.human_readable_name
        card.data.dataset_info["citation"] = self.citation_bibtex
        card.data.dataset_info["homepage"] = self.source_url

        card.data["pretty_name"] = self.human_readable_name
        card.data["dataset_description"] = self.description
        card.data["license"] = self.license
        card.data["source_url"] = self.source_url

        if self.paperswithcode_id:
            card.data["paperswithcode_id"] = self.paperswithcode_id

        if self.arxiv_id:
            card.data["arxiv_id"] = self.arxiv_id

        card.data["citation_bibtex"] = self.citation_bibtex
        card.data["citation_apa"] = self.citation_apa
        card.data["task_categories"] = ["image-classification"]
        card.data["hf_dataset_name"] = self.hf_dataset_name
        card.data["hf_org_name"] = self.hf_org_name

        if not self.hf_dataset:
            self.hf_dataset = load_dataset(self.hf_org_name + "/" + self.hf_dataset_name)

        card.data["report_markdown"] = report_dataset_content(self.hf_dataset)

        means, stds = compute_mean_and_std_dev(self.hf_dataset["train"])
        card.data["dataset_means"] = "[" + ", ".join([str(item) for item in means]) + "]"
        card.data["dataset_stds"] = "[" + ", ".join([str(item) for item in stds]) + "]"

        new_card = DatasetCard.from_template(card.data, template_str=DATACARD_TEMPLATE)
        new_card.push_to_hub(self.hf_org_name + "/" + self.hf_dataset_name)

    def show_details(self):
        """Pretty-print the Hub dataset's builder info and rendered card to the terminal.

        Reads the dataset builder info and dataset card from the Hub (network reads).
        """
        builder = load_dataset_builder(self.hf_org_name + "/" + self.hf_dataset_name)
        rich_print(builder.info)

        card = DatasetCard.load(self.hf_org_name + "/" + self.hf_dataset_name)
        rich_print(Markdown(card.text))

    def _push_to_hub(self):
        """Push the prepared dataset to the Hub, gated on ``push_to_hub``.

        No-op (logs a warning) when ``push_to_hub`` is False. Otherwise pushes
        ``self.hf_dataset`` with up to ``push_to_hub_retries`` attempts, then refreshes
        the dataset card via :meth:`update_dataset_metadata`. Logs an error if there is
        no dataset to push. Side effects: Hub dataset + card push.
        """
        if self.push_to_hub:
            if self.hf_dataset:
                logger.info(
                    f"Pushing «{self.human_readable_name}» to HuggingFace Hub as «{self.hf_org_name}/{self.hf_dataset_name}»."
                )
                # Cleaned here, at use, and not when the importer is built: a build sets the run's token on
                # the importer after it was composed. Neither spelling is quoted by what a failure says.
                given = self.hf_token
                token = source_backup.clean_token(given)
                tokens = (given, token)
                last_error = None
                for attempt in range(self.push_to_hub_retries):
                    try:
                        self.hf_dataset.push_to_hub(
                            self.hf_org_name + "/" + self.hf_dataset_name,
                            token=token,
                            private=self.hf_private,
                        )
                        last_error = None
                        break
                    except Exception as e:
                        last_error = e
                        logger.warning(
                            f"Push to hub attempt {attempt + 1}/{self.push_to_hub_retries} failed, retrying. "
                            f"Cause: {source_backup.hub_error_text(e, tokens)}."
                        )

                # Exhausting every retry used to fall through to update_dataset_metadata()
                # and return normally, so a push that never succeeded reported success and
                # the card was refreshed for a dataset that was never uploaded.
                if last_error is not None:
                    failure = RuntimeError(
                        f"Failed to push «{self.hf_dataset_name}» to the HuggingFace Hub after "
                        f"{self.push_to_hub_retries} attempts. Last error: {source_backup.hub_error_text(last_error, tokens)}"
                    )
                    # Chained to the client's error only when that quotes no credential: a traceback prints both.
                    if source_backup.quotes_a_credential(last_error, tokens):
                        raise failure from None
                    raise failure from last_error

                self.update_dataset_metadata()
            else:
                logger.error("No dataset to push.")
        else:
            logger.warning("Skipping pushing dataset to HuggingFace Hub, set push_to_hub=True to change this.")

    def cleanup(self):
        """Remove raw downloads and extracted files, gated on ``cleanup_after_processing``.

        No-op (logs an info message) when ``cleanup_after_processing`` is False. The
        prepared imagefolder is intentionally kept (the removal is commented out) so it
        can be reused on a later run. Side effects: deletes ``raw_dir`` and extracted
        files from disk.
        """
        if self.cleanup_after_processing:
            logger.info("Removing downloaded and intermediate files.")
            if self.download_manager:
                self.download_manager.delete_extracted_files()

            if self.raw_dir and self.raw_dir.exists():
                rmtree(self.raw_dir, ignore_errors=True)

            # if self.imagefolder_dir and self.imagefolder_dir.exists():
            #    rmtree(self.imagefolder_dir, ignore_errors=True)
        else:
            logger.info("Keeping downloaded and intermediate files, set cleanup_after_processing=True to change this.")

    def import_dataset(self) -> Union[Dataset, DatasetDict]:
        """Run the full import lifecycle for this source dataset.

        Steps: (re)build the imagefolder when missing or
        ``force_imagefolder_preparation`` is set — downloading + extracting and calling
        the subclass :meth:`_prepare_imagefolder`; optionally drop unreadable images
        when ``check_image_file_integrity``; load the imagefolder as a HuggingFace
        ``imagefolder`` dataset (mapping ``train``/``validation``/``val``/``test``
        subdirectories to splits, or a single ``train`` split when none exist); then
        push to the Hub (gated on ``push_to_hub``) and clean up.

        Side effects: network downloads, extensive disk writes under ``data_dir``, and
        an optional Hub push. Sets ``self.hf_dataset``.

        Raises:
            RuntimeError: If extraction failed and no raw data is available to prepare
                the imagefolder.
        """
        # `.incomplete` and `.lock` do NOT count as raw data. A download that died
        # mid-stream leaves both behind, and counting them made this report a cache hit
        # that does not exist: planktonset1.0's raw_dir held nothing but a 116 MB
        # `.incomplete` and a 0-byte `.lock`, so the run announced it was "resolving
        # extracted paths from cache" and then refetched the whole archive from byte 0.
        # Anyone reading that log — including anyone debugging why this source keeps
        # failing — was told a resume was happening that datasets does not implement.
        raw_exists = self.raw_dir.exists() and any(
            not entry.endswith((".incomplete", ".lock")) for entry in os.listdir(self.raw_dir)
        )

        need_to_build_imagefolder = not self.imagefolder_is_complete() or self.force_imagefolder_preparation

        # A table extracted before the imagefolder changes, or before a re-download, does not
        # describe what follows. It is removed first: a failure below must not leave it for
        # the next run to reuse.
        if need_to_build_imagefolder or self.force_download:
            self.invalidate_metadata(downloads=self.force_download)

        if need_to_build_imagefolder:
            if raw_exists:
                logger.info(f"Raw data already exists at {self.raw_dir}, resolving extracted paths from cache.")
            else:
                logger.info("Downloading and extracting dataset.")

            # A cached archive is reused rather than refetched; note that a PARTIAL one is
            # not resumed (see the DownloadConfig comment in _download_and_extract).
            self._download_and_extract()

            if getattr(self, "extracted_dirs", None) is None:
                raise RuntimeError("Cannot prepare imagefolder: extraction failed or raw data is unavailable.")

            logger.info(f"Preparing dataset as imagefolder in {self.imagefolder_dir}")
            # The subclass hook may assume the imagefolder ROOT exists. Most
            # implementations create it themselves as a side effect (copytree and
            # mkdir(parents=True) both create missing parents), but WHOI's per-class
            # `mkdir(exist_ok=True)` does not — on a data_dir that never held this
            # source, a from-scratch build raised FileNotFoundError here before copying
            # a single file.
            self.imagefolder_dir.mkdir(parents=True, exist_ok=True)
            self._prepare_imagefolder()

            # A hook that produced no IMAGES must fail here, loudly, naming itself.
            #
            # Every _prepare_imagefolder locates its class folders by walking a path it
            # believes the archive has, and `Path.glob` on a path that does not exist
            # returns an empty iterator rather than raising — so a layout that shifted by
            # one directory produces an EMPTY imagefolder and no error. That has now
            # happened three times: SYKE ZooScan (KI-22, which globbed PlanktonSet1's
            # accession path by mistake), whoi (whose nine archives wrap their classes in
            # a year directory), and it stays latent in every importer that still
            # hard-codes a subpath. Left unchecked the run continues for hours and dies
            # inside load_dataset with `Instruction "train" corresponds to no data!`,
            # which names neither the source nor the reason — or worse, pushes a silently
            # short dataset to the Hub.
            #
            # Images specifically, not merely files: copytree_filtered can carry junk
            # across (a stray .DS_Store), and a tree of nothing but junk is just as broken
            # as an empty one while passing an is_file() test. That is a deliberate
            # asymmetry with imagefolder_is_complete(), which stays on the cheaper
            # "any file" question because it runs on the REUSE path of every source on
            # every run, where this one runs once, right after preparation.
            #
            # A short-circuiting search, NOT a count: global_uvp5 (7.4M images) and whoi
            # (3.3M) would otherwise pay a full multi-million-entry rglob to learn one bit.
            if not any(path.suffix.lower() in IMAGE_SUFFIXES for path in self.imagefolder_dir.rglob("*")):
                raise RuntimeError(
                    f"«{self.human_readable_name or self.hf_dataset_name}»: "
                    f"{type(self).__name__}._prepare_imagefolder() finished but left no image files under "
                    f"{self.imagefolder_dir}. The extracted layout almost certainly differs from the path that "
                    f"method expects — inspect what was extracted under {self.raw_dir} ({self.extracted_dirs}), "
                    f"and prefer locating the class folders (find_class_root, or an rglob for the image files) "
                    f"over a hard-coded subpath."
                )

        else:
            logger.info(
                f"Using existing imagefolder at {self.imagefolder_dir}. Set force_imagefolder_preparation=True to rebuild."
            )

        if self.check_image_file_integrity:
            # rglob rather than a two-level listdir: importers that produce a split
            # layout (LenslessDatasetImporter's train/ + test/, ZooLakeDatasetImporter's
            # train_split/ ...) nest images one level deeper, and the flat version of
            # this walk handed those class DIRECTORIES to is_valid_image_file. That
            # returns False for a directory (IsADirectoryError subclasses OSError,
            # which IOError aliases), so the next line called os.remove on a directory
            # and raised uncaught — turning an opt-in integrity check into a crash on
            # exactly the layouts that need it most.
            candidates = [path for path in self.imagefolder_dir.rglob("*") if path.is_file()]

            for path in tqdm(
                candidates,
                desc="Validating images.",
                disable=not self.show_progress,
                leave=False,
            ):
                if not is_valid_image_file(path):
                    logger.warning(f"Invalid file {path} detected. Removing it from the dataset.")
                    os.remove(path)

            cleanup_imagefolder_empty_dirs(self.imagefolder_dir)

        # While the raw files are still on disk: cleanup() below removes them.
        self.ensure_metadata(refresh=self.force_download)

        logger.info(f"Loading imagefolder in {self.imagefolder_dir} as HuggingFace dataset.")

        root = Path(self.imagefolder_dir)

        split_aliases = {
            "train": ["train"],
            "validation": ["validation", "val"],
            "test": ["test"],
        }

        data_files = {}

        for canonical_split, aliases in split_aliases.items():
            for alias in aliases:
                split_path = root / alias
                if split_path.exists():
                    data_files[canonical_split] = str(split_path / "*/[!._]*")
                    break

        # No directory matched a canonical split alias, so take everything as train.
        # ZooLakeDatasetImporter reaches this branch even though it HAS splits: it names
        # them train_split/val_split/test_split, none of which is an alias above. The
        # resolver handles that by depth rather than by name — see resolve_imagefolder_glob.
        if not data_files:
            data_files = {"train": resolve_imagefolder_glob(root)}

        self.hf_dataset = load_dataset(
            "imagefolder",
            data_files=data_files,
            name=self.hf_dataset_name,
            save_infos=True,
            token=source_backup.clean_token(self.hf_token),
            num_proc=self.num_proc,
        )

        self._push_to_hub()
        self.cleanup()


class LenslessDatasetImporter(DatasetImporter):
    """Importer for the bundled lensless plankton dataset.

    Unlike URL-based sources, this dataset ships as a zip inside the
    ``planktonzilla.dataset_import.public_data`` package, so it overrides
    :meth:`_download_and_extract` to unzip locally. Its ``TRAIN_IMAGE`` / ``TEST_IMAGE``
    folders are renamed to the canonical ``train`` / ``test`` splits.
    """

    DATASET_FILENAME: Final[str] = "lensless_dataset"

    def download_targets(self) -> list[tuple[str, str]]:
        """The bundled zip: this source is never downloaded, so nothing is probed."""
        return [("bundled", str(Path(public_data.__path__[0]) / f"{self.DATASET_FILENAME}.zip"))]

    def _download_and_extract(self):
        """Unzip the bundled lensless dataset from ``public_data`` into ``raw_dir``."""
        dataset_path = Path(public_data.__path__[0])

        logger.info(f"Unzipping lensless zip {dataset_path / (self.DATASET_FILENAME + '.zip')}.")

        unzip(
            dataset_path / (self.DATASET_FILENAME + ".zip"),
            self.raw_dir,
            show_progress=self.show_progress,
        )
        self.extracted_dirs = self.raw_dir / self.DATASET_FILENAME

    def _prepare_imagefolder(self):
        if self.imagefolder_dir.exists():
            rmtree(self.imagefolder_dir, ignore_errors=True)
        self.imagefolder_dir.mkdir(exist_ok=True, parents=True)
        copytree(self.extracted_dirs, self.imagefolder_dir, dirs_exist_ok=True)
        (self.imagefolder_dir / "TRAIN_IMAGE").rename(self.imagefolder_dir / "train")
        (self.imagefolder_dir / "TEST_IMAGE").rename(self.imagefolder_dir / "test")


class ZooLakeDatasetImporter(ZooLakeMetadata, DatasetImporter):
    """Importer for the ZooLake dataset (lake zooplankton, predefined splits).

    The source ships ``train``/``val``/``test`` filename manifests that index into a
    flat ``zooplankton_0p5x`` image tree; :meth:`_prepare_imagefolder` reads those
    manifests (see :attr:`SPLIT_NAMES`) and copies each listed image into the matching
    ``<split>/<class>`` folder, preserving the original split assignment.
    """

    SPLIT_NAMES: ClassVar[Dict[str, str]] = {
        "train_split": "train_filenames.txt",
        "val_split": "val_filenames.txt",
        "test_split": "test_filenames.txt",
    }

    def _prepare_imagefolder(self):
        for split_name in tqdm(
            list(self.SPLIT_NAMES),
            desc="Processing original split",
            leave=False,
            position=0,
            disable=not self.show_progress,
        ):
            with open(
                Path(self.extracted_dirs) / "data" / "zoolake_train_test_val_separated" / self.SPLIT_NAMES[split_name]
            ) as f:
                lines = f.readlines()
                for line in tqdm(
                    lines,
                    desc=f"Moving files in {split_name}",
                    leave=False,
                    position=1,
                    disable=not self.show_progress,
                ):
                    _, _, _, class_name, folder, file_name = line.strip().split("/")

                    source_img_file = Path(self.extracted_dirs) / "data" / "zooplankton_0p5x" / class_name / folder / file_name

                    target_folder = self.imagefolder_dir / split_name / class_name

                    if not (source_img_file).exists():
                        logger.warning(f"In split {split_name} (class {class_name}) file {source_img_file} does not exist.")
                        continue

                    target_folder.mkdir(exist_ok=True, parents=True)

                    if (target_folder / file_name).exists():
                        logger.warning(f"File name duplicate {file_name}, skipping.")
                    else:
                        copy2(
                            source_img_file,
                            target_folder,
                        )


class ZooScanNetDatasetImporter(ZooScanEcoTaxaMetadata, DatasetImporter):
    """Importer for ZooScanNet (single, unsplit set of per-class folders).

    Copies each class folder under ``ZooScanNet/imgs`` into the imagefolder root.
    """

    def _prepare_imagefolder(self):
        for plankton_class_dir in tqdm(
            (Path(self.extracted_dirs) / "ZooScanNet" / "imgs").glob("*"),
            desc="Progress",
            leave=False,
            disable=not self.show_progress,
        ):
            copytree_filtered(plankton_class_dir, self.imagefolder_dir / plankton_class_dir.name)


class WHOIPlanktonDatasetImporter(WHOIMetadata, DatasetImporter):
    """Importer for the WHOI plankton dataset (multiple per-release archives).

    Iterates the extracted release folders and copies each release's per-class ``.png``
    images into the imagefolder root (merging classes across releases), then deletes
    each consumed release folder from ``raw_dir`` to save space.

    The class folders are LOCATED per release, not assumed to be the extraction root's
    immediate children: each archive wraps them in a year directory
    (``2014/<class>/*.png`` — verified against the live bitstreams' central
    directories, 2026-08-26). Iterating the extraction root itself created one EMPTY
    dir per year and copied nothing, which a later run then reused as if it were the
    built source.
    """

    def sidecar_targets(self) -> list[tuple[str, str]]:
        """The metadata files the backup keeps beside the archives, as far as the pins hold them.

        Empty without a backup: the extractor then asks the publisher (``metadata_urls``).
        """
        if self.backup is None:
            return []
        targets = [self.target_for(url) for url in self.metadata_urls if self.backup_entry_for(url)]
        return targets + self._backup_only_metadata_targets()

    def _backup_only_metadata_targets(self) -> list[tuple[str, str]]:
        headers = None if self.backup is None else self.backup.named(WHOI_HDR_ARCHIVE)
        return [self.backup_target(headers)] if headers else []

    def _metadata_entries(self) -> list[source_backup.BackupEntry]:
        """The pins of the metadata files, empty without a backup."""
        if self.backup is None:
            return []
        entries = [self.backup_entry_for(url) for url in self.metadata_urls] + [self.backup.named(WHOI_HDR_ARCHIVE)]
        return [entry for entry in entries if entry is not None]

    def _metadata_entries_to_read(self) -> list[source_backup.BackupEntry]:
        """The pins a run is going to read: none while the metadata table on disk is current."""
        if self.metadata_table_is_current() and not self.force_download:
            return []
        return self._metadata_entries()

    def missing_sidecars(self) -> list[Path]:
        """The pinned metadata files a run would fetch."""
        paths = [(self.whoi_backup_dir / entry.sha256[:16] / entry.path, entry) for entry in self._metadata_entries_to_read()]
        return [path for path, entry in paths if not path.is_file() or source_backup.pin_problem(path, entry)]

    def ensure_sidecars(self) -> dict[str, Path]:
        """Fetch the pinned metadata files; one the backup cannot serve is left to the publisher.

        Under ``raw_files_from=backup_only`` :meth:`fetch_from_backup` raises instead.
        """
        files = {}
        for entry in self._metadata_entries_to_read():
            path = self.fetch_from_backup(entry, directory=self.whoi_backup_dir)
            if path is not None:
                files[entry.name] = path
        return files

    def _probe_target(self, kind: str, location: str, *, timeout: int, session) -> ProbeResult:
        """A metadata file probed as a backup copy's fallback is as slow to answer as ever."""
        if location in self.metadata_urls:
            timeout = max(timeout, METADATA_PROBE_TIMEOUT)
        return super()._probe_target(kind, location, timeout=timeout, session=session)

    def backup_fallback_targets(self, entry: source_backup.BackupEntry) -> list[tuple[str, str]]:
        """The ``.hdr`` archive has no publisher URL: its fallback is one request per bin."""
        return [] if entry.name == WHOI_HDR_ARCHIVE else super().backup_fallback_targets(entry)

    def backup_fallback_note(self, entry: source_backup.BackupEntry) -> Optional[str]:
        if entry.name == WHOI_HDR_ARCHIVE:
            return "a real run asks the IFCB dashboard for each bin's .hdr instead"
        return super().backup_fallback_note(entry)

    def _prepare_imagefolder(self):
        releases = self.extracted_dirs
        # One manual archive extracts to a single path, not a list. Iterating that str would
        # take its characters for releases, the first of them "/".
        if isinstance(releases, (str, Path)):
            releases = [releases]
        for release_folder in tqdm(
            releases,
            desc="ImageFolder move progress",
            leave=False,
            position=0,
            disable=not self.show_progress,
        ):
            class_root = find_class_root(self.raw_dir / release_folder)
            for folder in tqdm(
                [item for item in class_root.glob("*") if item.is_dir()],
                desc=f"Moving release {release_folder}",
                leave=False,
                position=1,
                disable=not self.show_progress,
            ):
                (self.imagefolder_dir / folder.name).mkdir(exist_ok=True)
                for img_file in folder.glob("*.png"):
                    try:
                        copy2(folder / img_file, self.imagefolder_dir / folder.name)
                    except OSError:
                        logger.debug(f"File {folder / img_file} already in {self.imagefolder_dir / folder.name}.")
            # Only what was extracted under raw_dir is ours to delete.
            consumed = (self.raw_dir / release_folder).resolve()
            if self.raw_dir.resolve() in consumed.parents:
                rmtree(consumed, ignore_errors=True)


class JEDISystemsOceansCPICSDatasetImporter(JEDIOceansMetadata, DatasetImporter):
    """Importer for the JEDI Systems / Oceans CPICS validated dataset (nested zips).

    The ``CPICS_Validated`` payload contains nested per-release zips: this unzips each,
    deletes the now-redundant nested archive, fixes restrictive file permissions left by
    the inner zips, then moves each release's per-class ``.png`` images into the
    imagefolder root and removes the consumed release directory.
    """

    def _prepare_imagefolder(self) -> None:
        for zip_file in tqdm(
            sorted((Path(self.extracted_dirs) / "CPICS_Validated").glob("*.zip")),
            desc="Unzip progress",
            leave=False,
            disable=not self.show_progress,
        ):
            unzip(
                zip_file,
                Path(self.extracted_dirs) / "CPICS_Validated",
                show_progress=self.show_progress,
            )

            # nested zip files are an intermedite results, we delete them to save space
            Path(zip_file).unlink()

        # fixing file permissions issue in nested zips
        for file in (Path(self.extracted_dirs) / "CPICS_Validated").glob("*"):
            file.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IWUSR)  # owner read/write/excecute

        for release_dir in tqdm(
            sorted([item for item in (Path(self.extracted_dirs) / "CPICS_Validated").glob("*") if item.is_dir()]),
            desc="ImageFolder preparation",
            leave=False,
            position=0,
            disable=not self.show_progress,
        ):
            for class_folder in tqdm(
                [item for item in release_dir.glob("*") if item.is_dir()],
                desc=f"Moving release {release_dir.name}",
                leave=False,
                position=1,
                disable=not self.show_progress,
            ):
                (self.imagefolder_dir / class_folder.name).mkdir(exist_ok=True, parents=True)
                for img_file in class_folder.glob("*.png"):
                    try:
                        move(
                            class_folder / img_file,
                            self.imagefolder_dir / class_folder.name,
                        )
                    except OSError:
                        logger.debug(f"File {class_folder / img_file} already in {self.imagefolder_dir / class_folder.name}.")
            rmtree(release_dir, ignore_errors=True)


class UVP6NetDatasetImporter(UVP6EcoTaxaMetadata, DatasetImporter):
    """Importer for UVP6Net; copies each class folder under ``imgs`` into the root."""

    def _prepare_imagefolder(self):
        for plankton_class_dir in tqdm(
            (Path(self.extracted_dirs) / "imgs").glob("*"),
            desc="Progress",
            leave=False,
            disable=not self.show_progress,
        ):
            copytree_filtered(plankton_class_dir, self.imagefolder_dir / plankton_class_dir.name)


class ZooCAMNetDatasetImporter(ZooCAMPelgasMetadata, DatasetImporter):
    """Importer for ZooCamNet; copies each class folder under ``ZooCamNet/imgs``."""

    def _prepare_imagefolder(self):
        for plankton_class_dir in tqdm(
            (Path(self.extracted_dirs) / "ZooCamNet" / "imgs").glob("*"),
            desc="Progress",
            leave=False,
            disable=not self.show_progress,
        ):
            copytree_filtered(plankton_class_dir, self.imagefolder_dir / plankton_class_dir.name)


class FlowCAMNetDatasetImporter(FlowCamEcoTaxaMetadata, DatasetImporter):
    """Importer for FlowCamNet; copies each class folder under ``FlowCamNet/imgs``."""

    def _prepare_imagefolder(self):
        for plankton_class_dir in tqdm(
            (Path(self.extracted_dirs) / "FlowCamNet" / "imgs").glob("*"),
            desc="Progress",
            leave=False,
            disable=not self.show_progress,
        ):
            copytree_filtered(plankton_class_dir, self.imagefolder_dir / plankton_class_dir.name)


class ISIISNetDatasetImporter(ISIISEcoTaxaMetadata, DatasetImporter):
    """Importer for ISIISNet; copies each class folder under ``ISIISNet/imgs``."""

    def _prepare_imagefolder(self):
        for plankton_class_dir in tqdm(
            (Path(self.extracted_dirs) / "ISIISNet" / "imgs").glob("*"),
            desc="Progress",
            leave=False,
            disable=not self.show_progress,
        ):
            copytree_filtered(plankton_class_dir, self.imagefolder_dir / plankton_class_dir.name)


class PlanktoScopeDatasetImporter(PlanktoScopeEcoTaxaMetadata, DatasetImporter):
    """Importer for the PlanktoScope reference set.

    Copies each class folder under ``Planktoscope_reference/imgs``, skipping non-dirs
    and macOS junk entries (``._*``, ``.DS_Store``).
    """

    def _prepare_imagefolder(self):
        for plankton_class_dir in tqdm(
            (Path(self.extracted_dirs) / "Planktoscope_reference" / "imgs").iterdir(),
            desc="Progress",
            leave=False,
            disable=not self.show_progress,
        ):
            if (
                not plankton_class_dir.is_dir()
                or plankton_class_dir.name.startswith("._")
                or plankton_class_dir.name == ".DS_Store"
            ):
                continue

            copytree_filtered(plankton_class_dir, self.imagefolder_dir / plankton_class_dir.name)


class GlobalUVP5NetDatasetImporter(GlobalUVP5Metadata, DatasetImporter):
    """Importer for the Global UVP5 dataset, where labels come from a separate metadata file.

    The image archive has no class folders; instead an ``objects.tsv.gz`` (downloaded
    separately from :attr:`OBJECTS_URL`) maps each ``object_id`` to a ``taxon``.
    :meth:`_prepare_imagefolder` parses that mapping straight from the zip, creates one
    folder per taxon, then copies each image (named by object id) into its taxon folder
    using a bounded thread pool (network download + heavy disk I/O).
    """

    OBJECTS_URL = "https://www.seanoe.org/data/00964/107583/data/120871.zip"

    def download_targets(self) -> list[tuple[str, str]]:
        """The image archive AND the objects metadata zip.

        ``OBJECTS_URL`` is fetched from ``_prepare_imagefolder``, not from
        ``_download_and_extract``, so it is downloaded even by a ``refresh=rebuild`` that
        reuses the raw archive — and an import stops just as dead without it. A
        pre-flight that only looked at ``download_uris`` would miss it.

        Listed by the route the run takes for it (:meth:`target_for`): its backup copy
        when one is pinned and a backup is in use, the URL otherwise.
        """
        return [*super().download_targets(), self.target_for(self.OBJECTS_URL)]

    def _prepare_imagefolder(self):
        aux_dir = self.data_dir / "global_uvp5_aux"
        aux_dir.mkdir(parents=True, exist_ok=True)

        # --- Metadata (obj_id to taxo) ---
        dm = DownloadManager(
            # str base_path and num_proc=1 for the same reasons as the main archive
            # download in _download_and_extract; see the comments there. This one fetches
            # a single URL, so map_nested never reaches its parallel branch today — the
            # values match anyway so the two download sites cannot drift into disagreeing
            # about how a download is performed.
            base_path=str(aux_dir),
            data_dir=aux_dir,
            download_config=DownloadConfig(
                cache_dir=aux_dir,
                force_download=self.force_download,
                resume_download=self.resume_download,
                max_retries=self.max_download_retries,
                num_proc=1,
                disable_tqdm=not self.show_progress,
                # Same options as the main archive: this second download is a real one,
                # on the same host, and would be refused just the same without them.
                storage_options=self.storage_options(),
            ),
        )

        logger.info("Downloading objects metadata.")
        # Through fetch_uris like the main archive, with this directory as the download
        # cache to look in and a backup directory beside it: aux_dir is not under raw_dir
        # precisely so that the metadata outlives cleanup(), and its backup copy has to
        # outlive it for the same reason.
        zip_path = self.fetch_uris(self.OBJECTS_URL, dm, cache_dir=aux_dir, backup_dir=aux_dir / "backup")

        # --- Mapping ---
        mapping = {}
        logger.info("Parsing metadata directly from ZIP...")
        with ZipFile(zip_path, "r") as z:
            tsv_filename = next((name for name in z.namelist() if name.endswith("objects.tsv.gz")), None)
            if not tsv_filename:
                raise RuntimeError("objects.tsv.gz not found in zip")

            with z.open(tsv_filename) as gz_fileobj:
                with gzip.open(gz_fileobj, "rt", encoding="utf-8") as f:
                    reader = csv.reader(f, delimiter="\t")
                    header = next(reader)

                    try:
                        obj_idx = header.index("object_id")
                        taxon_idx = header.index("taxon")
                    except ValueError:
                        raise RuntimeError("Columns 'object_id' or 'taxon' missing in TSV.")

                    for row in reader:
                        mapping[row[obj_idx]] = row[taxon_idx]

        logger.info("Creating target directories...")
        unique_taxa = set(mapping.values())
        for taxon in unique_taxa:
            (self.imagefolder_dir / taxon).mkdir(parents=True, exist_ok=True)

        images_root = Path(self.extracted_dirs) / "images"
        copy_tasks = []

        logger.info("Mapping files to their target directories...")

        try:
            sample_dirs = [entry.path for entry in os.scandir(images_root) if entry.is_dir()]
        except FileNotFoundError:
            raise RuntimeError(f"Directory not found: {images_root}. Check your extracted_dirs path.")

        for sample_dir_path in tqdm(sample_dirs, desc="Scanning directories", leave=False, disable=not self.show_progress):
            for entry in os.scandir(sample_dir_path):
                if not entry.is_file():
                    continue

                object_id = entry.name.rsplit(".", 1)[0]
                taxon = mapping.get(object_id)

                dst = self.imagefolder_dir / taxon / entry.name

                copy_tasks.append((entry.path, dst))

        # --- MultiThread ---
        def copy_worker(task):
            src, dst = task
            if not dst.exists():
                try:
                    copy2(src, dst)
                except OSError as e:
                    logger.warning(f"Failed to copy {src}: {e}")

        if copy_tasks:
            max_threads = min(16, self.num_proc)
            logger.info(f"Starting multi-threaded copy with {max_threads} workers...")

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_threads) as executor:
                list(
                    tqdm(
                        executor.map(copy_worker, copy_tasks),
                        total=len(copy_tasks),
                        desc="Copying images",
                        disable=not self.show_progress,
                        leave=False,
                    )
                )
        else:
            logger.info("No new images to copy.")


class PlanktonSet1DatasetImporter(PlanktonSet1Metadata, DatasetImporter):
    """Importer for PlanktonSet-1 (NOAA NCEI accession 0127422).

    Copies the 121 class folders of the labeled ``FINAL_Plankton_Segments_*`` tree —
    60,736 JPEGs, ~104 MB — out of an accession archive that also carries a 258 MB
    metadata XML, a 34 MB ``solution.csv`` and the unlabeled NDSB ``test/`` tree.

    **The download is the hard part.** ``download_uris`` names NCEI's Archive Management
    System *download* endpoint, which does not serve a stored file: it tars the accession
    on demand. Measured 2026-08-27, that endpoint

    - needs ~22 s to emit a first byte and then streams at ~0.6 MB/s, so a full fetch is
      about an hour;
    - IGNORES ``Range`` — a ranged GET answers ``200``, not ``206`` — so nothing can
      resume it and every retry restarts at byte 0;
    - sends ``Transfer-Encoding: chunked`` with no ``Content-Length``, so a truncated
      body cannot be detected by size;
    - and returns ``503`` outright when busy (observed for a sustained period the same
      afternoon it had served 57 MB happily).

    An hour-long, unresumable, unverifiable transfer is why this source failed over and
    over. It is therefore fetched through :meth:`_fetch_archive_verified` rather than the
    ordinary ``DownloadManager`` path, which cuts the two-to-three archive builds per
    attempt down to one, catches a cut-short stream through the gzip framing, and retries
    for real.

    **So the generator is the last resort, not the first.** The data has not changed
    since 2015, so a stored copy of the archive is as good as a fresh one, and the import
    looks for one before it asks NCEI. With a backup in use (``raw_files_from``) that is
    first the backup's pinned copy of an archive the generator once built. Then come the
    config's ``archive_mirrors`` (KI-30): copies kept at a public address, each at a URL
    that cannot move and checked against its sha256 and size. The generator is asked only
    when none of them serves its pinned bytes, and under ``backup_only`` the backup is
    the only route.

    When every route fails there is NOAA's static FTP copy of the same accession, which
    ``manual_download_url`` points a human at. It carries no tarball, only the extracted
    tree, so ``scripts/mirror_planktonset1.py`` fetches it (~4.3 h at 4 workers) and
    packages it, and the result goes in ``manual_download_local_file_names``.

    Whatever the route, :meth:`_prepare_imagefolder` checks the class tree against the
    accession's known shape (``EXPECTED_*``) before copying a file, so a short or
    different archive stops the import instead of becoming a short dataset.
    """

    SUPPORTS_ARCHIVE_MIRRORS: ClassVar[bool] = True

    # The labeled tree of accession 0127422 v2.3, surveyed over FTP 2026-08-27 and matched
    # by every import since: 121 class folders, 60,736 images, 108,723,866 bytes. Dot-files
    # (macOS's ._* and .DS_Store) are not counted; they are not copied either.
    # scripts/mirror_planktonset1.py refuses to package anything else, and
    # tests/test_planktonset1_importer.py pins the two sets of numbers equal.
    EXPECTED_CLASSES: ClassVar[int] = 121
    EXPECTED_FILES: ClassVar[int] = 60_736
    EXPECTED_BYTES: ClassVar[int] = 108_723_866
    # class_tree_digest() of that tree: every image's bytes AND class, whatever the route.
    # None skips the check; scripts/mirror_planktonset1.py prints the value of the tree it packaged.
    EXPECTED_TREE_SHA256: ClassVar[Optional[str]] = None

    # Matched as a PREFIX, and searched for rather than walked to. The path used to be
    # hard-coded as `0127422/2.3/data/0-data/FINAL_Plankton_Segments_12082014` — five
    # segments, one of them the accession VERSION. `Path.glob` on a path that is not
    # there yields nothing rather than raising, so a 2.4 re-release (1.1, 2.2 and 2.3 all
    # exist upstream) would have silently produced an EMPTY imagefolder. That is the bug
    # that hit whoi and SYKE ZooScan; here it was latent, and this removes it.
    SEGMENTS_DIR_PREFIX: ClassVar[str] = "FINAL_Plankton_Segments"

    def _download_and_extract(self):
        """Obtain the archive — a pinned mirror first, the generator last — then extract it.

        A hand-downloaded archive (``manual_download_local_file_names``) shadows both, as
        everywhere else.

        With a backup in use its pinned copy comes before both: backup, mirrors, NCEI.
        That copy IS an archive the generator once built, so it is extracted and held to
        the same class-tree gate as a fresh NCEI download. Two steps the other sources
        take do not apply here: no earlier NCEI download is looked for on disk, and what
        NCEI serves is not compared with the pin. The generator builds its archive on
        request, so no two downloads are the same bytes.
        """
        if self.manual_download_local_file_names:
            return super()._download_and_extract()

        upstream = None
        if self.download_uris:
            upstream = self._downloadable_uris() if isinstance(self.download_uris, str) else self.download_uris[0]

        backup_failure = None
        if self.backup is not None:
            entry = self.backup_entry_for(upstream) if upstream else None
            if entry is not None:
                backup_failure = self._extract_backup_copy(entry)
                if backup_failure is None:
                    return None
            elif self.raw_files_from == "backup_only":
                raise RuntimeError(
                    f"«{self.backup.source}»: the archive is not in the backup pins ({self.backup.description}), and "
                    "raw_files_from=backup_only forbids taking it from a mirror or from NCEI. Set "
                    "raw_files_from=backup to download what the backup does not hold, or raw_files_from=origin to "
                    "skip the backup."
                )
            else:
                self._say_not_pinned("the archive", "a mirror or NCEI")

        archive, mirror_failures = self._fetch_from_mirrors()

        if archive is None and upstream:
            try:
                archive = self._fetch_archive_verified(upstream, self.raw_dir / "0127422.2.3.tar.gz")
            except RuntimeError as e:
                if not mirror_failures and backup_failure is None:
                    raise
                message = str(e)
                if mirror_failures:
                    tried = "\n".join(f"  - {failure}" for failure in mirror_failures)
                    message += f"\nThe pinned mirror(s) were tried first and failed too:\n{tried}"
                if backup_failure is not None:
                    message += (
                        f"\nThe backup ({self.backup.description}) was tried before any of them and could not serve "
                        f"the archive: {backup_failure}"
                    )
                raise RuntimeError(message) from e

        if archive is None and mirror_failures:
            raise RuntimeError(
                "Every pinned mirror failed and download_uris is empty:\n"
                + "\n".join(f"  - {failure}" for failure in mirror_failures)
            )

        if archive is not None:
            # A bare string, NOT a one-element list: DownloadManager.extract mirrors the
            # structure it is given, and _prepare_imagefolder does Path(self.extracted_dirs).
            # And an absolute one: extract() joins a relative path onto raw_dir, where a
            # relative data_dir would be counted twice.
            self.manual_download_local_file_names = os.path.abspath(archive)

        return super()._download_and_extract()

    def _extract_backup_copy(self, entry: source_backup.BackupEntry) -> Optional[str]:
        """Fetch, extract and check the backup's copy of the archive; None when it is good, else why not.

        On None the extraction is in place (``extracted_dirs``) and passed the class-tree
        gate. The gate runs here as well as in :meth:`_prepare_imagefolder` because of
        what a rejection means for THIS copy. The advice the gate gives, to remove the
        archive so that it is fetched again, cannot help: a pinned archive comes back
        byte for byte. What can be wrong without the archive being wrong is the
        EXTRACTION: ``datasets`` reuses any non-empty one it finds, and a run killed
        while extracting leaves a short one. So a rejected extraction is removed and the
        archive extracted once more, and only a tree that is wrong when freshly
        extracted counts as a copy the backup could not serve: the mirrors and NCEI
        follow, or under ``backup_only`` the import stops and says so.
        """
        path, error = self._try_backup(entry)
        if path is None:
            return error.reason

        problem = None
        for fresh in (False, True):
            self.manual_download_local_file_names = str(path)
            super()._download_and_extract()
            try:
                segments_root = self._segments_root()
                problem = self._class_tree_problem(segments_root)[0]
                problem = None if problem is None else f"the class tree at {segments_root} {problem}"
            except RuntimeError as e:
                # No class folder anywhere in the extraction: as wrong as a short tree.
                problem = str(e)
            if problem is None:
                return None

            discarded = self._discard_extraction()
            self.manual_download_local_file_names = None
            self.extracted_dirs = None
            if fresh or discarded is None:
                break
            logger.warning(
                f"The extraction of the backup copy «{entry.path}» at {discarded} is not the accession's class tree "
                f"({problem}). An interrupted run leaves such an extraction behind, so it was removed and the archive "
                "is extracted again."
            )

        reason = f"its pinned copy «{entry.path}» does not hold the accession's class tree: {problem}"
        if self.raw_files_from == "backup_only":
            raise RuntimeError(
                f"«{self.human_readable_name or self.hf_dataset_name}»: the backup {self.backup.description} cannot "
                f"serve this source, {reason}. Nothing was copied. Removing the copy would not help: it matches its "
                "pin and would be fetched again byte for byte. raw_files_from=origin imports the archive from NCEI "
                "instead (raw_files_from=backup tries the mirrors and NCEI after the backup); the pin itself needs "
                "looking at."
            )
        logger.warning(
            f"The backup {self.backup.description} cannot serve this source, {reason}. The extraction was discarded; "
            "trying the pinned mirror(s) and NCEI instead."
        )
        return reason

    def _segments_root(self) -> Path:
        """Locate the labeled class tree inside the extraction, wherever it sits."""
        root = Path(self.extracted_dirs)

        for candidate in sorted(root.rglob(f"{self.SEGMENTS_DIR_PREFIX}*")):
            if candidate.is_dir():
                return candidate

        # No FINAL_ tree: either the accession renamed it or this is a hand-downloaded
        # archive of a different shape. Fall back to the layout-independent scan every
        # other importer in this file now uses, rather than to an empty imagefolder.
        logger.warning(
            f"No «{self.SEGMENTS_DIR_PREFIX}*» directory under {root}; falling back to find_class_root(). "
            f"Note the accession also ships an unlabeled test/ tree and a train/ duplicate."
        )
        return find_class_root(root)

    def _class_tree_problem(self, segments_root: Path) -> tuple[Optional[str], tuple[int, int, int]]:
        """How the class tree at ``segments_root`` differs from the accession's, and what was counted.

        ``(problem, (classes, files, bytes))``, the problem None for the accession's own
        tree. Apart from :meth:`_verify_class_tree`, which turns a problem into the
        error, so that a caller with another remedy to offer can word its own.
        """
        files = class_tree_files(segments_root)
        classes = {relative.split("/", 1)[0] for relative, _ in files}
        found = (len(classes), len(files), sum(path.stat().st_size for _, path in files))
        expected = (self.EXPECTED_CLASSES, self.EXPECTED_FILES, self.EXPECTED_BYTES)

        problem = None
        if found != expected:
            problem = (
                f"holds {found[0]} classes / {found[1]} files / {found[2]} bytes, but accession 0127422 v2.3 has "
                f"{expected[0]} / {expected[1]} / {expected[2]}"
            )
        elif self.EXPECTED_TREE_SHA256 and (digest := class_tree_digest(files)) != self.EXPECTED_TREE_SHA256:
            problem = (
                f"has the right counts but tree digest {digest}, not {self.EXPECTED_TREE_SHA256}: some image's "
                f"bytes or class differ from the published tree"
            )
        return problem, found

    def _verify_class_tree(self, segments_root: Path) -> None:
        """Refuse a class tree that is not the accession's, before anything is copied.

        Counted the way :meth:`_prepare_imagefolder` copies (:func:`class_tree_files`): the
        non-dot folders directly under ``segments_root``, and every non-dot file inside
        them. Then, when ``EXPECTED_TREE_SHA256`` is set, the tree's digest, which also
        catches an image changed in place or moved to another class. Before the copy and
        not after it, because a copied imagefolder is REUSED by later runs without being
        looked at again (``imagefolder_is_complete`` asks only whether it holds a file),
        so a wrong tree that reached it would stay wrong.

        On failure the extraction is removed as well (:meth:`_discard_extraction`).
        ``datasets`` keys extractions on the archive's path and reuses any non-empty one,
        so an extraction cut short by a killed run would otherwise fail this check on
        every later run, however good the archive.

        Raises:
            RuntimeError: Naming what was found, what was expected, and the archive.
        """
        problem, found = self._class_tree_problem(segments_root)

        if problem:
            discarded = self._discard_extraction()
            retry = (
                f"The extraction at {discarded} was removed, so the next run extracts the archive again; if it "
                f"fails the same way, the archive"
                if discarded
                else "The archive"
            )
            raise RuntimeError(
                f"«{self.human_readable_name or self.hf_dataset_name}»: the class tree at {segments_root} {problem}. "
                f"Nothing was copied. {retry} ({self.manual_download_local_file_names or self.extracted_dirs}) is "
                f"incomplete or not the accession's: remove it (a downloaded copy is fetched again), or rebuild it "
                f"with scripts/mirror_planktonset1.py."
            )

        verified = "counts and tree digest" if self.EXPECTED_TREE_SHA256 else "counts"
        logger.info(f"Class tree verified ({verified}): {found[0]} classes, {found[1]} files, {found[2]} bytes.")

    def _discard_extraction(self) -> Optional[Path]:
        """Remove this run's extraction if it lives under ``raw_dir``; return what was removed.

        Only an extraction ``datasets`` made inside this importer's own ``raw_dir`` is
        touched, never a directory somewhere else that ``extracted_dirs`` was pointed at.
        """
        if not self.extracted_dirs:
            return None
        extracted = Path(self.extracted_dirs).resolve()
        if extracted.is_dir() and extracted != self.raw_dir.resolve() and extracted.is_relative_to(self.raw_dir.resolve()):
            rmtree(extracted, ignore_errors=True)
            return extracted
        return None

    def _prepare_imagefolder(self):
        segments_root = self._segments_root()
        self._verify_class_tree(segments_root)
        logger.info(f"Copying PlanktonSet-1 class folders from {segments_root}.")

        for plankton_class_dir in tqdm(
            sorted(segments_root.glob("*")),
            desc="Progress",
            leave=False,
            disable=not self.show_progress,
        ):
            if (
                not plankton_class_dir.is_dir()
                or plankton_class_dir.name.startswith(".")
                or plankton_class_dir.name.startswith("._")
                or plankton_class_dir.name == ".DS_Store"
            ):
                continue

            copytree_filtered(plankton_class_dir, self.imagefolder_dir / plankton_class_dir.name)


class SYKEIFCB2022DatasetImporter(DatasetImporter):
    """Importer for the SYKE IFCB 2022 set; copies class folders under ``labeled_20201020``."""

    def _prepare_imagefolder(self):
        for plankton_class_dir in tqdm(
            (Path(self.extracted_dirs) / "labeled_20201020").glob("*"),
            desc="Progress",
            leave=False,
            disable=not self.show_progress,
        ):
            copytree_filtered(plankton_class_dir, self.imagefolder_dir / plankton_class_dir.name)


class FairdataPackagedDatasetImporter(DatasetImporter):
    """Base for sources published through Fairdata (Etsin) rather than at a stable URL.

    Fairdata serves no direct ``.zip``: a dataset is obtained by asking the Download
    API to package it, waiting for that to finish, then authorizing a single-use
    download. Setting ``fairdata_pid`` runs that flow automatically; leaving it unset
    falls back to the usual ``manual_download_local_file_names`` route, which reports
    exactly which file is missing and where to get it.

    Everything here is source-independent, so a subclass supplies only
    :meth:`_prepare_imagefolder`. Extracted from ``SYKEZooScan2024DatasetImporter``,
    which was the sole Fairdata source until DAPlankton joined it — the alternative
    was copying the single-use-token download below, whose whole reason for existing
    is a failure mode that is invisible until it happens.

    With a backup in use the package comes from there instead, the Etsin flow being what
    the import falls back to; see :meth:`_download_and_extract`.
    """

    # The route by which pz_backup_sources files a Fairdata package in the pins.
    BACKUP_ROUTE: ClassVar[str] = "fairdata"

    def download_targets(self) -> list[tuple[str, str]]:
        """Fairdata packages this dataset on demand, unless a manual copy shadows it.

        The precedence is the one ``_download_and_extract`` applies below — manual file,
        then PID, then ``download_uris`` (empty in the shipped config).

        With a backup in use the PID's target is the pinned package, since that is what
        the run takes; the PID itself is then that package's fallback
        (:meth:`backup_fallback_targets`), probed only when the backup cannot serve it.
        """
        if self.fairdata_pid and not self.manual_download_local_file_names:
            package = self._pinned_package()
            return [("fairdata", self.fairdata_pid)] if package is None else [self.backup_target(package)]
        return super().download_targets()

    def backup_fallback_targets(self, entry: source_backup.BackupEntry) -> list[tuple[str, str]]:
        """The package's fallback is the Etsin flow, which the pre-flight probes by PID."""
        if entry.route == self.BACKUP_ROUTE and self.fairdata_pid:
            return [("fairdata", self.fairdata_pid)]
        return super().backup_fallback_targets(entry)

    def _pinned_package(self) -> Optional[source_backup.BackupEntry]:
        """The backup's copy of the package Fairdata builds for ``fairdata_pid``, or None.

        None when no backup is in use and when the pins hold no such file. Found by its
        route AND its name (``<pid>.zip``, the name the package has under ``raw_dir``):
        the copy of another PID's package is no stand-in for this one's.
        """
        if self.backup is None or not self.fairdata_pid:
            return None
        wanted = f"{self.fairdata_pid}.zip"
        return next((entry for entry in self.backup.for_route(self.BACKUP_ROUTE) if entry.name == wanted), None)

    def _package_on_disk(self, package: source_backup.BackupEntry) -> Optional[str]:
        """The package an earlier run left at ``raw_dir/<pid>.zip``, when it IS the pinned file.

        What :meth:`_publisher_copy_on_disk` is to a ``download_uris`` file: Fairdata
        served it before the backup was the default, or while the backup was out of
        reach. Matching the pin makes it the file the backup holds, so it is used
        without any request and whatever ``force_download`` says, and the archive in it
        is not extracted a second time. One that does not match is left where it is: it
        is what Fairdata served, and the Etsin flow decides about it should the backup
        fail as well.
        """
        target = self.raw_dir / f"{self.fairdata_pid}.zip"
        if not target.is_file() or source_backup.pin_problem(target, package) is not None:
            return None
        self._explain_refresh()
        logger.info(
            f"The Fairdata package that was downloaded from its publisher to {target} matches the backup pin of "
            f"«{package.path}»: using it."
        )
        return os.path.abspath(target)

    def _fetch_single_use(self, url: str) -> Path:
        """Download an authorized Fairdata URL exactly once, into ``raw_dir``.

        The URL authorises ONE download. Measured against the live service on
        2026-08-04, per token: HEAD then GET both answer 200, but a *completed* GET
        consumes it and the next GET is ``401 UNAUTHORIZED``.

        That is fatal to the usual path, because it makes two requests: ``datasets``
        calls ``fsspec_head`` (``HTTPFileSystem.info``, which falls back to a ranged GET
        when HEAD discloses no size — this service discloses none) and then
        ``fsspec_get``. The first consumes the token and the real download fails, which
        is what an import did until this method existed. So the package is fetched once,
        here, and handed to the ordinary hand-downloaded-archive path.

        Written to a ``.part`` file and renamed only on success: a half-downloaded
        package that looked complete would be reused by the next run and fail in
        ``extract`` instead, hours later and nowhere near the cause.
        """
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        target = self.raw_dir / f"{self.fairdata_pid}.zip"

        if target.exists() and not self.force_download:
            logger.info(f"Reusing the Fairdata package already at {target} (force_download=True to re-fetch).")
            return target

        partial = target.with_suffix(".part")
        logger.info(f"Downloading the Fairdata package to {target}.")

        with requests.get(
            url,
            stream=True,
            timeout=self.http_timeout,
            headers={"User-Agent": self.http_user_agent},
        ) as response:
            response.raise_for_status()
            declared = int(response.headers.get("Content-Length") or 0)
            with (
                open(partial, "wb") as handle,
                tqdm(
                    total=declared or None,
                    unit="B",
                    unit_scale=True,
                    desc="Fairdata package",
                    disable=not self.show_progress,
                    leave=False,
                ) as progress,
            ):
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    handle.write(chunk)
                    progress.update(len(chunk))

        written = partial.stat().st_size
        if declared and written != declared:
            partial.unlink(missing_ok=True)
            raise RuntimeError(
                f"The Fairdata package for «{self.fairdata_pid}» stopped at {naturalsize(written)} of "
                f"{naturalsize(declared)}. The download token is single-use, so retry from the start rather than "
                f"resuming — re-run the import."
            )

        partial.replace(target)
        logger.info(f"Fairdata package downloaded ({naturalsize(written)}).")
        return target

    def _download_and_extract(self):
        """Obtain the package when a PID is configured, then extract it as a hand-downloaded archive.

        With a backup in use the package is the pinned one: the copy already at
        ``raw_dir/<pid>.zip`` when it is that file, else the backup's, which stays in
        :attr:`backup_dir`. Nothing taken from the backup is ever written to
        ``raw_dir/<pid>.zip``, the path ``pz_backup_sources`` reads as what Fairdata
        served. Only when the backup cannot serve it does the Etsin flow run, exactly as
        it does without a backup. What that flow downloads is not compared with the pin:
        Fairdata builds a package on request, so two of them need not be the same bytes.
        """
        if self.fairdata_pid and not self.manual_download_local_file_names:
            package = self._pinned_package()
            archive = None
            if package is not None:
                archive = self._package_on_disk(package) or self.fetch_from_backup(package)
            elif self.raw_files_from == "backup_only":
                raise RuntimeError(
                    f"«{self.backup.source}»: the Fairdata package {self.fairdata_pid}.zip is not in the backup pins "
                    f"({self.backup.description}), and raw_files_from=backup_only forbids taking it from Fairdata. Set "
                    "raw_files_from=backup to download what the backup does not hold, or raw_files_from=origin to "
                    "skip the backup."
                )
            elif self.backup is not None:
                self._say_not_pinned(f"the Fairdata package {self.fairdata_pid}.zip", "Fairdata")

            if archive is None:
                resolved = resolve_fairdata_download_url(
                    self.fairdata_pid,
                    api_base=self.fairdata_api_base,
                    timeout=self.http_timeout,
                    poll_attempts=self.fairdata_poll_attempts,
                    poll_interval=self.fairdata_poll_interval,
                    source_url=self.source_url,
                    user_agent=self.http_user_agent,
                )
                logger.info(f"Fairdata resolved «{self.fairdata_pid}» to a download URL.")
                # NOT assigned to download_uris: that hands the single-use URL to
                # DownloadManager, which requests it twice. See _fetch_single_use.
                archive = self._fetch_single_use(resolved)

            # A bare string, NOT a one-element list: DownloadManager.extract mirrors the
            # structure it is given, so a list makes extracted_dirs a list, and every
            # _prepare_imagefolder starts with Path(self.extracted_dirs).
            # And an absolute one: extract() joins a relative path onto raw_dir, where a
            # relative data_dir would be counted twice.
            self.manual_download_local_file_names = os.path.abspath(archive)

        return super()._download_and_extract()


class SYKEZooScan2024DatasetImporter(FairdataPackagedDatasetImporter):
    """Importer for the SYKE ZooScan 2024 set.

    Copies each class folder from
    ``0127422/2.3/data/FINAL_Plankton_Segments_12082014``.

    The archive is published through Fairdata (Etsin), so the download itself is
    inherited from :class:`FairdataPackagedDatasetImporter`; only the layout below is
    specific to this source.

    The package is a zip containing another zip, so the outer extraction must be
    unwrapped before the class folders are reachable — verified against the real
    archive on 2026-08-01::

        <package>.zip
          SYKE-plankton_ZooScan_2024/readme.md
          SYKE-plankton_ZooScan_2024/SYKE-plankton_ZooScan_2024.zip
            SYKE-plankton_ZooScan_2024/images/SYKE-plankton_ZooScan_2024/<class>/*.png
            SYKE-plankton_ZooScan_2024/class_splits/…
            __MACOSX/…                       (junk; copytree_filtered drops it)

    The 20 class folders that produces match the 20 ``sykezooscan2024`` ``Raw_Labels``
    in ``planktonzilla_taxonomy.csv`` exactly.
    """

    def _prepare_imagefolder(self):
        root = Path(self.extracted_dirs)

        # Unwrap the nested archive. The previous implementation instead globbed
        # "0127422/2.3/data/FINAL_Plankton_Segments_12082014" — the NOAA accession path
        # belonging to PlanktonSet1, which does not exist anywhere in this archive, so
        # the loop silently iterated nothing and produced an EMPTY imagefolder.
        for nested in sorted(root.rglob("*.zip")):
            logger.info(f"Extracting nested archive {nested.name}.")
            unzip(nested, nested.parent, show_progress=self.show_progress)

        # Located rather than hard-coded: the class folders sit three levels down, under
        # images/<dataset name>/, and a re-release that renames a wrapper would break a
        # fixed path again.
        class_root = find_class_root(root)

        class_dirs = [dir for dir in _subdirectories(class_root) if _holds_images(dir)]
        for plankton_class_dir in tqdm(
            class_dirs,
            desc="Progress",
            leave=False,
            disable=not self.show_progress,
        ):
            copytree_filtered(plankton_class_dir, self.imagefolder_dir / plankton_class_dir.name)

        cleanup_imagefolder_empty_dirs(self.imagefolder_dir)


class MedPlanktonSetDatasetImporter(MedPlanktonSetMetadata, DatasetImporter):
    """Importer for MedPlanktonSet — labeled IFCB images from the Mediterranean Sea.

    Source: ``IFCB_images.zip`` from Zenodo record 15471023 (see
    ``configs/dataset_import/medplanktonset.yaml``). The archive holds one folder per
    labeled class; ``planktonzilla_taxonomy.csv`` maps 139 ``medplanktonset``
    ``Raw_Labels`` (``Akashiwo_sanguinea``, ``Centric_diatoms``, ``Chaetoceros_spp``,
    …) onto the shared taxonomy, and those names are the class folder names.

    Unlike its sibling importers this one does not hard-code the path from the
    extraction root to the class folders — it locates them with
    :func:`find_class_root`, so a wrapper directory in the archive does not matter.

    .. warning::
       The archive's internal layout has NOT been verified against the real download:
       Zenodo was unreachable from the environment this importer was written in. The
       layout-independent scan is what makes that acceptable rather than a guess, but
       the first real run should be done with ``show_progress=true`` and its reported
       class count checked against the 139 ``medplanktonset`` rows in the taxonomy CSV.
       A mismatch means the scan found the wrong level, not that the CSV is wrong.
    """

    def _prepare_imagefolder(self):
        class_root = find_class_root(Path(self.extracted_dirs))

        # find_class_root scores a directory by how many subdirectories hold images, so
        # the winner may still have image-free siblings (a stray "metadata/" folder, a
        # "docs/"). Copying those would create class folders whose only members are
        # non-image files, which the imagefolder loader then tries to decode — so
        # select on image content here, the same test the scan itself used.
        class_dirs = [dir for dir in _subdirectories(class_root) if _holds_images(dir)]

        for plankton_class_dir in tqdm(
            class_dirs,
            desc="Progress",
            leave=False,
            disable=not self.show_progress,
        ):
            copytree_filtered(plankton_class_dir, self.imagefolder_dir / plankton_class_dir.name)

        # Belt and braces: a class folder whose every image was a macOS junk file is
        # dropped by copytree_filtered's ignore patterns and arrives empty.
        cleanup_imagefolder_empty_dirs(self.imagefolder_dir)
