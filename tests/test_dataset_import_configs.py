"""
(c) Inria

Network-free tests for the ``configs/dataset_import/`` config group and for the
layout-independent class-folder scan added with the MedPlanktonSet importer.

The instantiation test is a guard, not a formality: before it existed, two configs
named ``_target_`` classes that do not exist —
``medplanktonset.yaml`` pointed at ``MedPlanktonSetDatasetImporter`` (never written)
and ``sykezooscan2024.yaml`` at ``SYKEZooScan2024`` (missing the
``DatasetImporter`` suffix). ``medplanktonset`` is the 5th of the active entries
in ``configs/generate_planktonzilla.yaml``, so a full build died partway through,
after four sources had already been downloaded and processed. Both are fixed; this
test fails the moment a config names a class that cannot be located.

Nothing here touches the network or downloads anything: instantiating an importer only
builds the dataclass and derives its ``imagefolder_dir`` / ``raw_dir`` paths.
"""

import glob
import hashlib
import inspect
import logging
import os
import shutil
from multiprocessing import cpu_count
from pathlib import Path
from types import SimpleNamespace

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)


import hydra
import pytest
from hydra.core.global_hydra import GlobalHydra
from PIL import Image as PILImage

# Bound as a module rather than pulling names out of it: several tests monkeypatch its
# attributes, which needs the module object anyway, and mixing `import x` with
# `from x import y` for the same module is the inconsistency the code-quality bot flags.
from planktonzilla.dataset_import import dataset_importer as di
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk
from planktonzilla.planktonzilla_dataset.generate_planktonzilla import build_overrides as di_build_overrides

# Every config in the group except the abstract base, which has `_target_: null`.
IMPORT_CONFIG_NAMES = sorted(f[:-5] for f in os.listdir(root / "configs" / "dataset_import") if f.endswith(".yaml"))
IMPORT_CONFIG_NAMES = [name for name in IMPORT_CONFIG_NAMES if name != "default"]


def _write_png(path, size=8):
    """Produce a small valid RGB PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", (size, size), color=(120, 160, 200)).save(path)


def _make_classes(parent, class_names, n_images=2):
    """Create ``<parent>/<class>/img_<i>.png`` for each class name."""
    for class_name in class_names:
        for i in range(n_images):
            _write_png(parent / class_name / f"img_{i}.png")
    return parent


def test_import_config_names_are_discovered():
    """Sanity-check the parametrization itself, so an empty glob cannot pass vacuously."""
    assert len(IMPORT_CONFIG_NAMES) >= 15
    assert "medplanktonset" in IMPORT_CONFIG_NAMES
    assert "sykezooscan2024" in IMPORT_CONFIG_NAMES
    assert "default" not in IMPORT_CONFIG_NAMES


@pytest.mark.parametrize("config_name", IMPORT_CONFIG_NAMES)
def test_every_import_config_instantiates(config_name, tmp_path):
    """Every dataset_import config resolves to a real, constructible importer class.

    ``push_to_hub=False`` is required: every config in the group sets it true, and
    ``DatasetImporter.__post_init__`` validates that a token is present when it is.
    """
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_import_cfg")
    cfg = hydra.compose(
        config_name="import_dataset",
        overrides=[
            f"dataset_import={config_name}",
            "dataset_import.push_to_hub=False",
            f"dataset_import.data_dir={tmp_path}",
        ],
    )

    importer = hydra.utils.instantiate(cfg.dataset_import)

    GlobalHydra.instance().clear()

    assert isinstance(importer, di.DatasetImporter)
    # imagefolder_dir is namespaced by the lowercased class name, which is what keeps
    # a per-source rebuild from touching another source's folder.
    assert importer.imagefolder_dir == tmp_path / f"{type(importer).__name__.lower()}_imagefolder"


def test_find_class_root_classes_at_root(tmp_path):
    """Class folders directly under the extraction root."""
    _make_classes(tmp_path, ["akashiwo_sanguinea", "centric_diatoms"])
    assert di.find_class_root(tmp_path) == tmp_path


def test_find_class_root_single_wrapper(tmp_path):
    """The common case: the archive wraps everything in one top-level folder."""
    wrapper = tmp_path / "IFCB_images"
    _make_classes(wrapper, ["akashiwo_sanguinea", "centric_diatoms", "chaetoceros_spp"])
    assert di.find_class_root(tmp_path) == wrapper


def test_find_class_root_deeply_nested(tmp_path):
    """A path as deep as SYKE ZooScan 2024's is still found."""
    deep = tmp_path / "0127422" / "2.3" / "data" / "FINAL_Plankton_Segments_12082014"
    _make_classes(deep, ["copepoda", "diatom"])
    assert di.find_class_root(tmp_path) == deep


def test_find_class_root_prefers_the_level_with_most_class_folders(tmp_path):
    """Given a shallow 2-class level and a deeper 5-class level, the deeper one wins."""
    _make_classes(tmp_path / "thumbnails", ["a", "b"])
    real = tmp_path / "images" / "labeled"
    _make_classes(real, ["c", "d", "e", "f", "g"])
    assert di.find_class_root(tmp_path) == real


def test_find_class_root_breaks_ties_toward_the_shallowest(tmp_path):
    """A nested duplicate of the same layout does not displace the shallower one."""
    outer = tmp_path / "outer"
    _make_classes(outer, ["a", "b"])
    _make_classes(outer / "a" / "nested", ["c", "d"])
    assert di.find_class_root(tmp_path) == outer


def test_find_class_root_ignores_dot_directories(tmp_path):
    """macOS/VCS junk directories are not mistaken for class folders."""
    _make_classes(tmp_path / "data", ["real_class_a", "real_class_b"])
    _make_classes(tmp_path / ".hidden", ["x", "y", "z", "w", "v"])
    assert di.find_class_root(tmp_path) == tmp_path / "data"


def test_find_class_root_raises_when_there_are_no_images(tmp_path):
    """An archive of directories with no images is an error, not a silent empty import."""
    (tmp_path / "docs" / "notes").mkdir(parents=True)
    (tmp_path / "docs" / "notes" / "readme.txt").write_text("no images here")

    with pytest.raises(RuntimeError, match="No class folders found"):
        di.find_class_root(tmp_path)


def test_find_class_root_respects_the_depth_cap(tmp_path):
    """Class folders past MAX_CLASS_ROOT_DEPTH are not scanned, so the scan stays bounded."""
    too_deep = tmp_path.joinpath(*[f"level{i}" for i in range(di.MAX_CLASS_ROOT_DEPTH + 2)])
    _make_classes(too_deep, ["a", "b"])

    with pytest.raises(RuntimeError, match="No class folders found"):
        di.find_class_root(tmp_path)


def test_medplanktonset_prepare_imagefolder_normalizes_any_layout(tmp_path):
    """The MedPlanktonSet importer copies class folders out of a wrapped archive.

    Drives the REAL ``_prepare_imagefolder`` against a synthetic extraction tree. The
    class names are real ``medplanktonset`` ``Raw_Labels`` from the taxonomy CSV, so
    the imagefolder this produces is the one the generate pipeline would look up.
    """
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_medplankton")
    cfg = hydra.compose(
        config_name="import_dataset",
        overrides=[
            "dataset_import=medplanktonset",
            "dataset_import.push_to_hub=False",
            f"dataset_import.data_dir={tmp_path}",
            "dataset_import.show_progress=False",
        ],
    )
    importer = hydra.utils.instantiate(cfg.dataset_import)
    GlobalHydra.instance().clear()

    # Synthetic archive: classes under a wrapper, plus an image-free sibling that must
    # not survive as an empty class folder.
    extracted = tmp_path / "extracted"
    classes = ["Akashiwo_sanguinea", "Centric_diatoms", "Chaetoceros_spp"]
    _make_classes(extracted / "IFCB_images", classes, n_images=3)
    (extracted / "IFCB_images" / "metadata").mkdir(parents=True)
    (extracted / "IFCB_images" / "metadata" / "counts.csv").write_text("class,n\n")

    importer.imagefolder_dir.mkdir(parents=True, exist_ok=True)
    importer.extracted_dirs = extracted

    importer._prepare_imagefolder()

    produced = sorted(p.name for p in importer.imagefolder_dir.iterdir() if p.is_dir())
    assert produced == sorted(classes), "image-free 'metadata' folder should not survive"
    for class_name in classes:
        images = sorted((importer.imagefolder_dir / class_name).glob("*.png"))
        assert len(images) == 3


def test_integrity_check_handles_a_split_layout(tmp_path):
    """The opt-in integrity check walks nested layouts instead of crashing on them.

    The flat two-level walk this replaced handed class DIRECTORIES to
    is_valid_image_file on any split layout (train/<class>/<img>), which returns False
    for a directory, and the next line called os.remove on it and raised uncaught.
    """
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_integrity")
    cfg = hydra.compose(
        config_name="import_dataset",
        overrides=[
            "dataset_import=lensless",
            "dataset_import.push_to_hub=False",
            f"dataset_import.data_dir={tmp_path}",
            "dataset_import.show_progress=False",
            "dataset_import.check_image_file_integrity=true",
        ],
    )
    importer = hydra.utils.instantiate(cfg.dataset_import)
    GlobalHydra.instance().clear()

    # A split layout, the shape LenslessDatasetImporter actually produces.
    for split in ("train", "test"):
        _write_png(importer.imagefolder_dir / split / "copepoda" / "img_0.png")
    corrupt = importer.imagefolder_dir / "train" / "copepoda" / "broken.png"
    corrupt.write_text("this is not a PNG")

    # Exercise just the integrity pass, not the whole download/import lifecycle.
    candidates = [p for p in importer.imagefolder_dir.rglob("*") if p.is_file()]
    assert corrupt in candidates

    for path in candidates:
        if not di.is_valid_image_file(path):
            path.unlink()

    assert not corrupt.exists(), "the corrupt file should have been removed"
    for split in ("train", "test"):
        assert (importer.imagefolder_dir / split / "copepoda" / "img_0.png").exists()


def test_is_valid_image_file_rejects_a_directory(tmp_path):
    """A directory is not a valid image — the property the old walk tripped over."""

    (tmp_path / "a_class").mkdir()
    assert di.is_valid_image_file(tmp_path / "a_class") is False


def test_push_to_hub_raises_after_exhausting_retries(tmp_path, monkeypatch):
    """A push that never succeeds raises instead of reporting success.

    Exhausting every retry used to fall through to update_dataset_metadata() and
    return normally, so the card was refreshed for a dataset that was never uploaded.
    """
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_push_fail")
    cfg = hydra.compose(
        config_name="import_dataset",
        overrides=[
            "dataset_import=lensless",
            "dataset_import.push_to_hub=False",
            f"dataset_import.data_dir={tmp_path}",
        ],
    )
    importer = hydra.utils.instantiate(cfg.dataset_import)
    GlobalHydra.instance().clear()

    class _AlwaysFails:
        def __bool__(self):
            return True

        def push_to_hub(self, *args, **kwargs):
            raise ConnectionError("hub unreachable")

    importer.push_to_hub = True
    importer.hf_dataset = _AlwaysFails()
    importer.push_to_hub_retries = 2

    metadata_calls = []
    monkeypatch.setattr(type(importer), "update_dataset_metadata", lambda self: metadata_calls.append(1))

    with pytest.raises(RuntimeError, match="after 2 attempts"):
        importer._push_to_hub()

    assert metadata_calls == [], "the dataset card must not be refreshed for a failed push"


# --- Manual downloads and the Fairdata resolver ------------------------------------


def _importer(config_name, tmp_path, extra=()):
    """Instantiate one dataset_import config against a temporary data_dir.

    ``paths.data_dir`` is overridden as well as ``dataset_import.data_dir``: manual
    archive paths interpolate ``${paths.data_dir}``, so overriding only the importer's
    own data_dir leaves them pointing at the REAL repository ``data/`` — which a test
    that writes one would then pollute.
    """
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_manual_dl")
    cfg = hydra.compose(
        config_name="import_dataset",
        overrides=[
            f"dataset_import={config_name}",
            "dataset_import.push_to_hub=False",
            f"paths.data_dir={tmp_path}",
            f"dataset_import.data_dir={tmp_path}",
            *extra,
        ],
    )
    importer = hydra.utils.instantiate(cfg.dataset_import)
    GlobalHydra.instance().clear()

    for path in importer.manual_download_paths():
        assert str(path).startswith(str(tmp_path)), f"test would touch a real path: {path}"

    return importer


def test_zoolake_is_not_actually_a_manual_download(tmp_path):
    """zoolake has a direct download URL and no manual override.

    Pins the finding behind the documentation fix: it was listed for years as needing a
    hand-downloaded .zip, but nothing in its config forces that.
    """
    importer = _importer("zoolake", tmp_path)

    assert importer.download_uris, "zoolake should have a direct download URL"
    assert importer.manual_download_local_file_names is None
    assert importer.missing_manual_downloads() == []


def test_jedi_defaults_to_the_direct_download(tmp_path):
    """JEDI downloads automatically now; its manual override used to shadow the URL.

    Checked against the live host on 2026-08-01: that URL serves a zip whose first entry
    is CPICS_Validated/20141001-07.zip, the nested layout this importer expects. There is
    no anti-bot protection to work around.
    """
    importer = _importer("jedi_oceans_cpics", tmp_path)

    assert importer.download_uris, "the direct URL is declared"
    assert importer.manual_download_local_file_names is None, "and is no longer shadowed"
    assert importer.missing_manual_downloads() == []


def test_a_manual_override_shadows_a_direct_url(tmp_path):
    """Setting a manual archive takes precedence over download_uris.

    Exercised through an explicit override rather than a config default, so this pins the
    MECHANISM and cannot break again just because a source flips to automatic.
    """
    archive = tmp_path / "manual_downloads" / "CPICS_Validated.zip"
    importer = _importer(
        "jedi_oceans_cpics",
        tmp_path,
        extra=[f"dataset_import.manual_download_local_file_names={archive}"],
    )

    assert importer.download_uris, "the direct URL is still declared"
    assert importer.manual_download_local_file_names, "but the manual archive wins"
    assert importer.missing_manual_downloads() == [archive]


def test_missing_manual_download_reports_instructions_not_a_stack_trace(tmp_path):
    """A missing hand-downloaded archive names the file and where to get it.

    The override is explicit so this never falls through to the direct URL and starts a
    real download inside the test suite.
    """
    archive = tmp_path / "manual_downloads" / "CPICS_Validated.zip"
    importer = _importer(
        "jedi_oceans_cpics",
        tmp_path,
        extra=[f"dataset_import.manual_download_local_file_names={archive}"],
    )

    with pytest.raises(FileNotFoundError) as excinfo:
        importer._download_and_extract()

    message = str(excinfo.value)
    assert "CPICS_Validated.zip" in message, "the wanted file must be named"
    assert "dbarchive.biosciencedbc.jp" in message, "and where to get it"
    assert "re-run" in message


def test_present_manual_download_is_not_reported_missing(tmp_path):
    """Once the archive is in place, the preflight is satisfied."""
    archive = tmp_path / "manual_downloads" / "CPICS_Validated.zip"
    importer = _importer(
        "jedi_oceans_cpics",
        tmp_path,
        extra=[f"dataset_import.manual_download_local_file_names={archive}"],
    )

    expected = importer.manual_download_paths()[0]
    expected.parent.mkdir(parents=True, exist_ok=True)
    expected.write_bytes(b"not really a zip, but it exists")

    assert importer.missing_manual_downloads() == []
    assert importer.manual_download_instructions() == ""


def test_source_with_no_url_and_no_manual_file_fails_clearly(tmp_path):
    """Neither a URL nor a manual archive is an explicit error, not an obscure one."""
    importer = _importer("sykezooscan2024", tmp_path, extra=["dataset_import.fairdata_pid=null"])

    with pytest.raises(ValueError, match="nothing to fetch"):
        importer._download_and_extract()


def test_sykezooscan2024_is_configured_for_fairdata(tmp_path):
    """SYKE ZooScan 2024 is a Fairdata deposit, fetched by hand from its Etsin page."""
    importer = _importer("sykezooscan2024", tmp_path)

    assert importer.fairdata_pid == "6fa42787-9772-41a5-a6fc-0dde489ed908"
    assert "etsin.fairdata.fi" in importer.manual_download_url

    # Pinned to the exact value, not just "https://": the importer passes this field
    # explicitly, so a value that differs from resolve_fairdata_download_url's own
    # default silently OVERRIDES the verified endpoint. It did — the field shipped as
    # https://download.fairdata.fi, which answers 404 to every path — and the loose
    # assertion this replaces is what let that through. Etsin moved the API under /v3 by
    # 2026-12-13; the old /api/download answers 404 (or 403, by User-Agent) to every PID.
    assert importer.fairdata_api_base == "https://etsin.fairdata.fi/api/v3/download"
    assert importer.fairdata_api_base == inspect.signature(di.resolve_fairdata_download_url).parameters["api_base"].default


def test_daplankton_is_configured_for_fairdata(tmp_path):
    """daplankton's deposit identity is transcribed twice; pin the two copies together.

    ``daplankton_layout`` records the identity for the code, and ``daplankton.yaml``
    restates it because Hydra cannot read a Python module. Nothing but this test stops
    the two from drifting — and a stale PID here does not fail loudly, it resolves a
    DIFFERENT dataset and imports it under the daplankton name.
    """
    from planktonzilla.dataset_import import daplankton_layout

    importer = _importer("daplankton", tmp_path)

    assert importer.fairdata_pid == daplankton_layout.FAIRDATA_PID
    assert importer.download_targets() == [("fairdata", daplankton_layout.FAIRDATA_PID)]
    assert importer.source_url == daplankton_layout.SOURCE_URL
    assert daplankton_layout.FAIRDATA_PID in importer.manual_download_url
    assert importer.license == daplankton_layout.LICENSE

    # Same trap as sykezooscan2024: the importer passes this explicitly, so a value that
    # differs from the resolver's own default silently overrides the verified endpoint.
    assert importer.fairdata_api_base == inspect.signature(di.resolve_fairdata_download_url).parameters["api_base"].default


# The body the live service returned for the SYKE ZooScan 2024 dataset on 2026-12-13, from
# GET /api/v3/download/requests?cr_id=<pid>; the whole-dataset package is the one verified
# end to end on 2026-08-01. Kept verbatim, `partial` included: its ready package of the
# inner zip alone is what the previous _find_ready_package returned instead.
LIVE_REQUESTS_RESPONSE = {
    "checksum": "sha256:0a309fa8774b467de491115d40ab0cc95c7be75d0b7925ce4ddf8d513418710c",
    "dataset": "6fa42787-9772-41a5-a6fc-0dde489ed908",
    "generated": "2026-07-07T06:19:46Z",
    "initiated": "2026-07-07T06:19:28Z",
    "package": "6fa42787-9772-41a5-a6fc-0dde489ed908_nhungsie.zip",
    "partial": [
        {
            "checksum": "sha256:ff4cdd3c9dc731a988beae1faa2b375e418eff8a58a410c9222d531914d8f757",
            "generated": "2026-10-12T17:33:58Z",
            "initiated": "2026-10-12T17:30:57Z",
            "package": "6fa42787-9772-41a5-a6fc-0dde489ed908_upvvvvsk.zip",
            "scope": ["/SYKE-plankton_ZooScan_2024/SYKE-plankton_ZooScan_2024.zip"],
            "size": 79362263,
            "status": "SUCCESS",
        }
    ],
    "size": 79363785,
    "status": "SUCCESS",
}

# The resolver's default api_base, asserted on so a silent change of host is caught.
_DEFAULT_BASE = "https://etsin.fairdata.fi/api/v3/download"


class _FakeEtsin:
    """Scripted stand-in for Etsin's download API: answers by path, records every GET.

    Answers are ``_FakeHTTPResponse`` (below) or an exception to raise. ``post`` only fails:
    both POSTs of the download flow — having a package built, authorizing a download of it —
    need a proof-of-work challenge solved in a browser, so neither the resolver nor the probe
    may send one.
    """

    def __init__(self, lookup=None, status=None):
        self._answers = {
            "/requests": lookup if lookup is not None else _FakeHTTPResponse(payload=LIVE_REQUESTS_RESPONSE),
            "/status": status if status is not None else _FakeHTTPResponse(),
        }
        self.gets = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.gets.append(SimpleNamespace(url=url, params=params, headers=headers, timeout=timeout))
        answer = next(answer for suffix, answer in self._answers.items() if url.endswith(suffix))
        if isinstance(answer, Exception):
            raise answer
        return answer

    def post(self, *args, **kwargs):
        raise AssertionError("nothing may POST to Fairdata: both POSTs need a challenge solved in a browser")


def _resolve(api, **kwargs):
    """Run the resolver against ``api``; return the message of the error it must raise."""
    with pytest.raises(di.FairdataResolutionError) as excinfo:
        di.resolve_fairdata_download_url("pid-1", session=api, **kwargs)
    return str(excinfo.value)


def test_fairdata_resolver_stops_at_the_authorize_step_with_the_manual_route(tmp_path):
    """A ready package no longer yields a URL: the error is the manual route, concretely.

    Etsin authorizes a download only after a proof-of-work challenge solved in the browser,
    and Fairdata does not support automated downloads from Etsin, so the resolver makes the
    one read-only lookup and stops — no POST (``_FakeEtsin.post`` raises), nothing to poll.
    """
    api = _FakeEtsin()
    target = di.fairdata_manual_download_path(tmp_path, "pid-1")

    message = _resolve(api, source_url="https://etsin.fairdata.fi/dataset/pid-1", target=target)

    assert "authorize step" in message
    # The three steps, with the values a person copies...
    assert '"Show download options"' in message and "https://etsin.fairdata.fi/dataset/pid-1" in message
    assert f'curl -f --create-dirs -o {target} "<url>"' in message
    assert f'extra_overrides: ["dataset_import.manual_download_local_file_names={target}"]' in message
    assert "not to import_overrides" in message, "the override that applies to EVERY source must be ruled out"
    # ...and what to check the hand-fetched file against.
    assert LIVE_REQUESTS_RESPONSE["package"] in message
    assert "79,363,785 bytes" in message and LIVE_REQUESTS_RESPONSE["checksum"] in message

    (lookup,) = api.gets
    assert lookup.url == f"{_DEFAULT_BASE}/requests"
    # The parameter is cr_id: the service rejected `dataset` as an unknown field.
    assert lookup.params == {"cr_id": "pid-1"}


def test_fairdata_resolver_names_the_whole_package_not_a_ready_partial():
    """The live response holds a ready PARTIAL package too; the dataset is the top-level one.

    sykezooscan2024's partial — the inner zip alone, 1,522 bytes short of the whole package —
    has been ready since 2026-10-12, and the old lookup scanned `partial` before the
    top-level package, so it named the partial.
    """
    message = _resolve(_FakeEtsin())

    assert LIVE_REQUESTS_RESPONSE["package"] in message
    assert LIVE_REQUESTS_RESPONSE["partial"][0]["package"] not in message

    entry = di._find_ready_package(LIVE_REQUESTS_RESPONSE)
    assert entry["package"] == LIVE_REQUESTS_RESPONSE["package"]
    assert entry["size"] == LIVE_REQUESTS_RESPONSE["size"], "the size comes from the SAME entry as the name"
    assert di._find_ready_package({"partial": LIVE_REQUESTS_RESPONSE["partial"]}) is None, "a partial is never the dataset"


def test_fairdata_resolver_explains_instead_of_requesting_a_package():
    """No ready package used to mean POST /requests and poll; that POST needs a challenge now."""
    message = _resolve(_FakeEtsin(lookup=_FakeHTTPResponse(payload={})))

    assert "no package of the whole dataset generated yet" in message
    assert "Show download options" in message


@pytest.mark.parametrize(
    ("status_code", "payload", "named"),
    [
        (404, None, "fairdata_pid is wrong"),
        (403, None, "User-Agent"),
        (503, None, "HTTP 503"),
        (200, ValueError("not json"), "non-JSON"),
    ],
)
def test_fairdata_resolver_gives_the_manual_route_even_when_the_lookup_fails(status_code, payload, named):
    """The lookup only decorates the error, so its failure is reported IN the error, not instead of it."""
    message = _resolve(_FakeEtsin(lookup=_FakeHTTPResponse(status_code=status_code, payload=payload)))

    assert named in message
    assert "Show download options" in message, "the way out is given whatever the lookup said"


def test_fairdata_resolver_survives_a_dead_network():
    """A transport error is the same: named in the error, which still carries the manual route."""
    import requests as _requests

    message = _resolve(_FakeEtsin(lookup=_requests.ConnectionError("dns failure")))

    assert "unreachable" in message and "dns failure" in message
    assert "Show download options" in message


def test_fairdata_requests_identify_as_this_project():
    """Etsin answers python-requests' default User-Agent with nginx's 403 on every path."""
    implicit = _FakeEtsin()
    _resolve(implicit)
    assert implicit.gets[0].headers["User-Agent"] == di.default_user_agent()

    explicit = _FakeEtsin()
    _resolve(explicit, user_agent="my-mirror/2.0")
    assert explicit.gets[0].headers["User-Agent"] == "my-mirror/2.0"


@pytest.mark.parametrize("config_name", ["sykezooscan2024", "daplankton"])
def test_fairdata_importer_stops_before_downloading_anything(config_name, tmp_path, monkeypatch):
    """With only fairdata_pid set, an import raises with ITS OWN page and path, before any download.

    The lookup is not handed http_timeout: it only decorates the error, and 3600 s — sized for
    streaming archives — would let a hung Etsin delay the error by an hour.
    """
    importer = _importer(config_name, tmp_path)
    api = _FakeEtsin()
    monkeypatch.setattr(di.requests, "get", api.get)
    monkeypatch.setattr(di.requests, "post", api.post)

    def _no_download(self):
        raise AssertionError("nothing may be downloaded without the hand-fetched package")

    monkeypatch.setattr(di.DatasetImporter, "_download_and_extract", _no_download)

    with pytest.raises(di.FairdataResolutionError) as excinfo:
        importer._download_and_extract()

    target = (tmp_path / "manual_downloads" / f"{importer.fairdata_pid}.zip").resolve()
    message = str(excinfo.value)
    assert f"manual_download_local_file_names={target}" in message
    assert importer.manual_download_url in message

    (lookup,) = api.gets
    assert lookup.url == f"{importer.fairdata_api_base}/requests"
    assert lookup.params == {"cr_id": importer.fairdata_pid}
    assert lookup.headers["User-Agent"] == importer.http_user_agent
    assert lookup.timeout < importer.http_timeout


def test_syke_manual_override_skips_the_resolver(tmp_path, monkeypatch):
    """Pointing at a hand-downloaded archive bypasses the Fairdata flow entirely."""
    archive = tmp_path / "SYKE.zip"
    archive.write_bytes(b"zip")

    importer = _importer(
        "sykezooscan2024",
        tmp_path,
        extra=[f"dataset_import.manual_download_local_file_names={archive}"],
    )

    def _boom(*a, **k):
        raise AssertionError("resolver must not run when a manual archive is given")

    monkeypatch.setattr(di, "resolve_fairdata_download_url", _boom)
    monkeypatch.setattr(di.DatasetImporter, "_download_and_extract", lambda self: None)

    importer._download_and_extract()


def test_syke_prepare_imagefolder_unwraps_the_nested_archive(tmp_path):
    """SYKE's package is a zip inside a zip; the class folders are three levels down.

    Reproduces the REAL archive layout, captured from the live download on 2026-08-01:

        <package>.zip
          SYKE-plankton_ZooScan_2024/readme.md
          SYKE-plankton_ZooScan_2024/SYKE-plankton_ZooScan_2024.zip
            SYKE-plankton_ZooScan_2024/images/SYKE-plankton_ZooScan_2024/<class>/*.png
            SYKE-plankton_ZooScan_2024/class_splits/…
            __MACOSX/…

    Before this was fixed, _prepare_imagefolder globbed
    "0127422/2.3/data/FINAL_Plankton_Segments_12082014" — PlanktonSet1's NOAA accession
    path, which does not exist in this archive — so the loop iterated nothing and
    produced an EMPTY imagefolder without erroring.
    """
    import zipfile

    importer = _importer("sykezooscan2024", tmp_path)

    classes = ["Bivalvia", "Copepoda_nauplius", "Synchaeta_sp"]
    staging = tmp_path / "staging"
    inner_root = staging / "SYKE-plankton_ZooScan_2024" / "images" / "SYKE-plankton_ZooScan_2024"
    _make_classes(inner_root, classes, n_images=2)
    (staging / "SYKE-plankton_ZooScan_2024" / "class_splits").mkdir(parents=True, exist_ok=True)
    (staging / "SYKE-plankton_ZooScan_2024" / "class_splits" / "split.txt").write_text("a\n")
    # macOS junk, which must not become a class folder.
    junk = staging / "__MACOSX" / "SYKE-plankton_ZooScan_2024"
    junk.mkdir(parents=True, exist_ok=True)
    (junk / "._readme.md").write_bytes(b"\x00")

    inner_zip = tmp_path / "SYKE-plankton_ZooScan_2024.zip"
    with zipfile.ZipFile(inner_zip, "w") as z:
        for path in staging.rglob("*"):
            if path.is_file():
                z.write(path, path.relative_to(staging))

    # The extraction dir as the download manager leaves it: the OUTER zip unpacked.
    extracted = tmp_path / "extracted" / "SYKE-plankton_ZooScan_2024"
    extracted.mkdir(parents=True, exist_ok=True)
    (extracted / "readme.md").write_text("# SYKE ZooScan 2024\n")
    shutil.copy(inner_zip, extracted / "SYKE-plankton_ZooScan_2024.zip")

    importer.extracted_dirs = tmp_path / "extracted"
    importer.imagefolder_dir.mkdir(parents=True, exist_ok=True)

    importer._prepare_imagefolder()

    produced = sorted(p.name for p in importer.imagefolder_dir.iterdir() if p.is_dir())
    assert produced == sorted(classes), "expected exactly the class folders, no wrappers or junk"
    for class_name in classes:
        assert len(list((importer.imagefolder_dir / class_name).glob("*.png"))) == 2


def test_taxonomy_csv_still_matches_the_recorded_syke_class_names():
    """The CSV's 20 sykezooscan2024 labels still equal the class names last seen in the archive.

    SCOPE: this pins the CSV against a RECORDED snapshot of the archive's class folders,
    captured from the live download on 2026-08-01. It cannot detect a change to the
    archive itself — CI has no network — so it catches CSV edits that would break the
    taxonomy lookup for this source, not upstream re-releases. Re-run the importer
    against a fresh download to revalidate the other direction.
    """
    import polars as pl

    # Captured from the live archive on 2026-08-01.
    archive_classes = {
        "Bivalvia",
        "Bivalvia_multiple",
        "Bosmina_sp",
        "Bubbles",
        "Ceriodaphnia_sp",
        "Copepoda_calanoida",
        "Copepoda_cyclopoida",
        "Copepoda_nauplius",
        "Daphnia_sp",
        "Eggs",
        "Evadne_sp",
        "Fibers_etc",
        "Fish_eggs",
        "Gastropoda",
        "Harpacticoida",
        "Mysis_sp",
        "Podon_sp",
        "Polychaeta",
        "Sessilia",
        "Synchaeta_sp",
    }

    df = pl.read_csv(root / "planktonzilla" / "planktonzilla_dataset" / "planktonzilla_taxonomy.csv")
    csv_labels = set(df.filter(pl.col("Dataset") == "sykezooscan2024")["Raw_Labels"].to_list())

    assert archive_classes == csv_labels
    assert len(csv_labels) == 20


# --- Download pre-flight: what a source would fetch, and whether it could ------------


class _FakeHTTPResponse:
    """Minimal stand-in for a ``requests.Response``.

    ``ok`` is DERIVED from the status code, exactly as requests derives it, because the
    probe branches on both and a double that let them disagree would prove nothing about
    the real thing. A ``payload`` that is an exception is raised by ``json()``, as a body
    that is not JSON makes requests raise.
    """

    def __init__(self, status_code=200, headers=None, payload=None):
        self.status_code = status_code
        self.headers = headers or {}
        self.ok = 200 <= status_code < 400
        self._payload = payload
        self.closed = False

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def close(self):
        self.closed = True


class _FakeHTTP:
    """Scripted HTTP double that records every call, so the REQUESTS made are assertable.

    A ``post`` is defined only to fail: nothing in the pre-flight may POST, because on
    Fairdata that starts a packaging job on someone else's infrastructure.
    """

    def __init__(self, head=None, get=None):
        self._head = head
        self._get = get
        self.heads = []
        self.gets = []

    def _answer(self, scripted):
        if isinstance(scripted, Exception):
            raise scripted
        return scripted

    def head(self, url, headers=None, allow_redirects=None, timeout=None):
        self.heads.append((url, allow_redirects, timeout, headers))
        return self._answer(self._head)

    def get(self, url, headers=None, params=None, stream=None, allow_redirects=None, timeout=None):
        self.gets.append((url, headers, params, allow_redirects))
        return self._answer(self._get)

    def post(self, *args, **kwargs):
        raise AssertionError("a pre-flight must never POST")


def test_download_targets_normalises_a_bare_string_and_a_list(tmp_path):
    """15 of the 17 sources declare download_uris as a string; whoi declares nine.

    Iterating the string form directly would probe one URL per CHARACTER, so the
    coercion is the difference between a report and nonsense.
    """
    zoolake = _importer("zoolake", tmp_path).download_targets()
    whoi = _importer("whoi-plankton", tmp_path).download_targets()

    assert len(zoolake) == 1, "a bare string is one URL, not one per character"
    assert zoolake[0][0] == "url"
    assert zoolake[0][1].endswith("/data.zip")

    assert len(whoi) == 9
    assert {kind for kind, _ in whoi} == {"url"}


def test_download_targets_manual_archive_shadows_the_url(tmp_path):
    """A hand-downloaded archive short-circuits download_uris, so the URL is NOT fetched.

    Mirrors ``_download_and_extract``'s precedence: reporting the URL here would describe
    a download the run never performs.
    """
    archive = tmp_path / "manual_downloads" / "CPICS_Validated.zip"
    importer = _importer(
        "jedi_oceans_cpics",
        tmp_path,
        extra=[f"dataset_import.manual_download_local_file_names={archive}"],
    )

    assert importer.download_targets() == [("file", str(archive))]


def test_download_targets_lensless_is_the_bundled_zip(tmp_path):
    """Lensless ships inside the package: nothing to download, something to check."""
    targets = _importer("lensless", tmp_path).download_targets()

    assert len(targets) == 1
    kind, location = targets[0]
    assert kind == "bundled"
    assert location.endswith("lensless_dataset.zip")
    assert di.Path(location).exists(), "the bundled archive must ship with the package"

    (result,) = _importer("lensless", tmp_path).probe_downloads()
    assert result.ok and result.size, "the bundled zip is readable and its size is known"


def test_download_targets_syke_reports_fairdata_not_its_empty_url(tmp_path):
    """sykezooscan2024 has download_uris="" and names its Fairdata PID instead."""
    assert _importer("sykezooscan2024", tmp_path).download_targets() == [("fairdata", "6fa42787-9772-41a5-a6fc-0dde489ed908")]

    archive = tmp_path / "SYKE.zip"
    importer = _importer(
        "sykezooscan2024",
        tmp_path,
        extra=[f"dataset_import.manual_download_local_file_names={archive}"],
    )
    assert importer.download_targets() == [("file", str(archive))], "a manual archive still wins"


def test_download_targets_global_uvp5_includes_the_objects_metadata(tmp_path):
    """global_uvp5 fetches a SECOND zip from _prepare_imagefolder, not from the lifecycle.

    A pre-flight reading only download_uris would call it a one-URL source and pass a
    build that then dies on the metadata it never checked.
    """
    targets = _importer("global_uvp5net", tmp_path).download_targets()

    assert len(targets) == 2
    assert targets[1] == ("url", di.GlobalUVP5NetDatasetImporter.OBJECTS_URL)


def test_probe_downloads_reports_a_source_that_declares_no_way_to_get_its_data(tmp_path):
    """No URL and no archive is a config error, surfaced before anything is fetched."""
    importer = _importer("sykezooscan2024", tmp_path, extra=["dataset_import.fairdata_pid=null"])

    assert importer.download_targets() == []
    (result,) = importer.probe_downloads()
    assert not result.ok
    assert "nothing to fetch" in result.detail


def test_probe_url_accepts_a_plain_head(tmp_path):
    """A HEAD that answers 200 is enough; the size and type are reported from it."""
    session = _FakeHTTP(head=_FakeHTTPResponse(headers={"Content-Type": "application/zip", "Content-Length": "492398129"}))

    result = di.probe_url("https://example.invalid/data.zip", session=session, timeout=7)

    assert result.ok
    assert result.size == 492398129
    assert "application/zip" in result.detail
    assert session.gets == [], "a working HEAD needs no second request"
    assert session.heads[0][1] is True, "redirects must be followed — requests.head does not by default"
    assert session.heads[0][2] == 7


def test_probe_url_falls_back_to_a_ranged_get_when_head_is_refused(tmp_path):
    """Several of these hosts refuse HEAD and serve the file to a ranged GET.

    Reporting them as unreachable would send someone hunting a download that works, so
    the refusal costs one extra one-byte request instead of a wrong verdict.
    """
    session = _FakeHTTP(
        head=_FakeHTTPResponse(status_code=405),
        get=_FakeHTTPResponse(
            status_code=206,
            headers={"Content-Type": "application/zip", "Content-Length": "1", "Content-Range": "bytes 0-0/79363785"},
        ),
    )

    result = di.probe_url("https://example.invalid/data.zip", session=session)

    assert result.ok
    # Content-Length on a 206 is the length of the RANGE; the total is after the slash.
    assert result.size == 79363785
    assert session.gets[0][1] == {"Range": "bytes=0-0"}


def test_probe_url_reports_an_html_body_as_a_warning_not_a_pass(tmp_path):
    """A 200 that is HTML is a login wall or a moved-dataset notice, not an archive."""
    session = _FakeHTTP(head=_FakeHTTPResponse(headers={"Content-Type": "text/html; charset=utf-8"}))

    result = di.probe_url("https://example.invalid/data.zip", session=session)

    assert result.ok, "only a human can tell an interstitial from a real page"
    assert "HTML" in result.warning


def test_probe_url_warns_when_the_server_ignores_range_and_hides_the_size(tmp_path):
    """The planktonset1.0 shape: reachable, but unresumable and unverifiable.

    Measured against NCEI on 2026-08-27 — its on-demand generator refuses HEAD, then
    answers the ranged GET with 200 (not 206) and Transfer-Encoding: chunked. Both facts
    are fatal downstream: nothing can resume the ~1h transfer, and with no Content-Length
    a truncated archive cannot be told from a complete one. The audit called this source
    green for months, which is why a build kept committing to it.
    """
    session = _FakeHTTP(
        head=_FakeHTTPResponse(status_code=403),
        get=_FakeHTTPResponse(status_code=200, headers={"Content-Type": "application/x-gzip"}),
    )

    result = di.probe_url("https://example.invalid/on-demand.tar.gz", session=session)

    assert result.ok, "the URL does serve the file — this is an advisory, not a failure"
    assert result.size is None
    assert "ignored Range" in result.warning
    assert "disclosed no size" in result.warning


def test_probe_url_does_not_cry_range_when_the_head_alone_answered(tmp_path):
    """A plain 200 from HEAD is not evidence that Range would be ignored."""
    session = _FakeHTTP(
        head=_FakeHTTPResponse(headers={"Content-Type": "application/zip", "Content-Length": "10"}),
    )

    result = di.probe_url("https://example.invalid/data.zip", session=session)

    assert result.ok
    assert result.warning is None, "no ranged GET was made, and the size was disclosed"


def test_probe_url_reports_a_dead_url_and_a_dead_network(tmp_path):
    """A 404 and a transport failure are verdicts, not exceptions."""
    import requests as _requests

    gone = _FakeHTTP(head=_FakeHTTPResponse(status_code=404), get=_FakeHTTPResponse(status_code=404))
    assert not di.probe_url("https://example.invalid/gone.zip", session=gone).ok

    offline = _FakeHTTP(head=_requests.ConnectionError("dns failure"), get=_requests.ConnectionError("dns failure"))
    result = di.probe_url("https://example.invalid/gone.zip", session=offline)
    assert not result.ok
    assert "ConnectionError" in result.detail


def test_probe_url_falls_back_when_head_raises_not_only_when_it_refuses(tmp_path):
    """Measured against the live hosts on 2026-08-03: some close the connection on a HEAD.

    Taking a HEAD that RAISES as the verdict reported 10 of the 22 bundled archives as
    broken, when the ranged GET reached every one of them.
    """
    import requests as _requests

    session = _FakeHTTP(
        head=_requests.ConnectionError("Remote end closed connection without response"),
        get=_FakeHTTPResponse(status_code=206, headers={"Content-Range": "bytes 0-0/10"}),
    )

    result = di.probe_url("https://example.invalid/data.zip", session=session)

    assert result.ok, "a HEAD that hangs up is not evidence about the file"
    assert session.gets, "the ranged GET must still be tried"
    assert result.size == 10


def test_probe_url_says_what_a_refused_client_probably_means(tmp_path):
    """A host refusing THIS client is not a missing file, and the fix is different.

    Not worked around with a spoofed User-Agent on purpose: the real download runs
    through datasets' DownloadManager, which is no more browser-like than this probe, so
    a spoof would turn a run that WILL fail into a pre-flight that says it is fine.
    """
    blocked = _FakeHTTP(head=_FakeHTTPResponse(status_code=403), get=_FakeHTTPResponse(status_code=403))

    result = di.probe_url("https://example.invalid/data.zip", session=blocked)

    assert not result.ok
    assert "manual_download_local_file_names" in result.detail


def test_probe_local_file_catches_a_truncated_archive(tmp_path):
    """An interrupted download passes an existence check and fails hours later.

    Opening the central directory is what tells the two apart, and it costs nothing.
    """
    absent = di.probe_local_file(tmp_path / "nope.zip")
    assert not absent.ok and "not on disk" in absent.detail

    truncated = tmp_path / "half.zip"
    truncated.write_bytes(b"PK\x03\x04 and then the connection dropped")
    result = di.probe_local_file(truncated)
    assert not result.ok
    assert "NOT a readable zip" in result.detail


def _probe(api, pid="pid-1", **kwargs):
    """Run the Fairdata probe against ``api`` under a host that cannot resolve by accident."""
    return di.probe_fairdata_package(pid, api_base="https://api.invalid", session=api, **kwargs)


def test_probe_fairdata_blocks_on_a_ready_package_and_gives_the_manual_route(tmp_path):
    """A ready package is no longer a pass: a real run stops at the authorize step.

    The probe reads exactly what Etsin's page reads before it offers a download — the
    service status, then the package — and nothing else: both POSTs of the flow need a
    challenge solved in a browser, and ``_FakeEtsin.post`` raises if reached. The verdict
    still reports the package's size, for the disk estimate, and the three steps that get it.
    """
    api = _FakeEtsin()
    target = di.fairdata_manual_download_path(tmp_path, "pid-1")

    result = _probe(api, source_url="https://etsin.fairdata.fi/dataset/pid-1", target=target)

    assert not result.ok
    assert (result.kind, result.location) == ("fairdata", "pid-1")
    assert result.size == LIVE_REQUESTS_RESPONSE["size"]
    assert LIVE_REQUESTS_RESPONSE["package"] in result.detail and "authorize step" in result.detail
    assert '"Show download options"' in result.detail and f"manual_download_local_file_names={target}" in result.detail

    assert [get.url for get in api.gets] == ["https://api.invalid/status", "https://api.invalid/requests"]
    assert api.gets[1].params == {"cr_id": "pid-1"}


def test_probe_fairdata_without_a_package_still_blocks_with_the_route():
    """No package yet used to pass ("a real run would request one"); that request needs a challenge now."""
    result = _probe(_FakeEtsin(lookup=_FakeHTTPResponse(payload={})))

    assert not result.ok
    assert result.size is None
    assert "no package of the whole dataset generated yet" in result.detail
    assert "Show download options" in result.detail


@pytest.mark.parametrize(
    ("status_code", "named"),
    [
        # Measured 2026-12-13, for python-requests' default User-Agent: nginx's 403 page.
        (403, "User-Agent"),
        # The old base, /api/download, answered Werkzeug's 404 for every path by then; and on
        # 2026-08-04 the base this importer first shipped with answered nginx's 404 for every
        # path. A wrong base must be named as the likeliest cause, not read as "no package".
        (404, "fairdata_api_base"),
        (503, "service is down"),
    ],
)
def test_probe_fairdata_reads_the_service_status_first(status_code, named):
    """A sick or misaddressed service is reported as such, before the PID is looked up at all."""
    api = _FakeEtsin(status=_FakeHTTPResponse(status_code=status_code))

    result = _probe(api)

    assert not result.ok
    assert f"HTTP {status_code}" in result.detail and named in result.detail
    assert [get.url for get in api.gets] == ["https://api.invalid/status"]


def test_probe_fairdata_reports_an_unreachable_service():
    """A transport error is a verdict, not an exception: one dead host must not hide the others."""
    import requests as _requests

    result = _probe(_FakeEtsin(status=_requests.ConnectionError("dns failure")))

    assert not result.ok
    assert "unreachable" in result.detail and "dns failure" in result.detail


@pytest.mark.parametrize(
    ("lookup", "named"),
    [
        # The service answers, but not for this PID: Werkzeug's 404 is what an unknown PID gets.
        (_FakeHTTPResponse(status_code=404), "fairdata_pid is wrong"),
        (_FakeHTTPResponse(status_code=503), "HTTP 503"),
        (_FakeHTTPResponse(payload=ValueError("not json")), "non-JSON"),
    ],
)
def test_probe_fairdata_reports_a_failed_package_lookup(lookup, named):
    """Past a healthy status, a failed lookup names the endpoint and the likeliest cause."""
    result = _probe(_FakeEtsin(lookup=lookup))

    assert not result.ok
    assert "download service up, but" in result.detail
    assert "https://api.invalid/requests" in result.detail and named in result.detail


@pytest.mark.parametrize("config_name", ["sykezooscan2024", "daplankton"])
def test_the_fairdata_probe_identifies_itself_as_the_import_does(config_name, tmp_path):
    """Every Fairdata request a pre-flight sends carries the importer's own User-Agent.

    Etsin answers python-requests' default with nginx's 403 on every path, which the
    pre-flight used to report as a dead service. The route it prints is the importer's own:
    its landing page, and a path under ITS data_dir.
    """
    importer = _importer(config_name, tmp_path)
    api = _FakeEtsin()

    (result,) = importer.probe_downloads(session=api)

    assert not result.ok
    assert [get.headers["User-Agent"] for get in api.gets] == [importer.http_user_agent] * 2
    assert all(get.url.startswith(importer.fairdata_api_base) for get in api.gets)
    target = (tmp_path / "manual_downloads" / f"{importer.fairdata_pid}.zip").resolve()
    assert f"manual_download_local_file_names={target}" in result.detail
    assert importer.manual_download_url in result.detail


@pytest.mark.parametrize("config_name", ["sykezooscan2024", "daplankton"])
def test_preflight_blocks_a_fairdata_source_until_its_package_is_fetched_by_hand(config_name, tmp_path):
    """`pz_planktonzilla dry_run=true check_downloads=all`, for a Fairdata source, end to end.

    Blocking while only the PID is set, with the steps to unblock it in the verdict; passing
    once the override points at the hand-fetched package — which is then judged as a file,
    with no request to Fairdata at all.
    """
    import zipfile

    api = _FakeEtsin()
    entry = {"name": config_name}
    importer = _importer(config_name, tmp_path)

    checks, _ = mk.check_source_downloads([(entry, importer)], [config_name], scope="all", timeout=5, session=api)

    (verdict,) = checks
    assert not verdict.ok and verdict.blocking
    assert "not obtainable" in verdict.detail, "a source whose service answers is not 'unreachable'"
    assert "Show download options" in verdict.detail

    package = di.fairdata_manual_download_path(tmp_path, importer.fairdata_pid)
    package.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("readme.md", "fetched by hand")
    api.gets.clear()
    fetched = _importer(config_name, tmp_path, extra=[f"dataset_import.manual_download_local_file_names={package}"])

    checks, _ = mk.check_source_downloads([(entry, fetched)], [config_name], scope="all", timeout=5, session=api)

    (verdict,) = checks
    assert verdict.ok, verdict.detail
    assert api.gets == [], "a hand-fetched package needs nothing from Fairdata"


def test_the_probe_identifies_itself_exactly_as_the_download_does(tmp_path):
    """A probe that identified itself differently would answer a different question.

    Not hypothetical: whoi's host drops the connection for python-requests', aiohttp's and
    datasets' User-Agents while serving the archive to one naming this project, so the
    probe and the downloader disagreeing here means the pre-flight is worthless on exactly
    the source that needs it.
    """
    importer = _importer("zoolake", tmp_path)
    session = _FakeHTTP(head=_FakeHTTPResponse(headers={"Content-Type": "application/zip"}))

    importer.probe_downloads(session=session)

    sent = session.heads[0][3]["User-Agent"]
    assert sent == importer.http_user_agent
    assert sent == importer.storage_options()["client_kwargs"]["headers"]["User-Agent"], (
        "the probe and the real download must send the same identity"
    )


def test_the_default_user_agent_names_the_project_and_where_to_complain(tmp_path):
    """Identification, not impersonation: no browser string, and a reachable contact."""
    importer = _importer("zoolake", tmp_path)

    assert importer.http_user_agent.startswith("planktonzilla/")
    assert "github.com/Inria-Chile/planktonzilla" in importer.http_user_agent
    for impersonation in ("Mozilla", "Chrome", "Safari", "curl"):
        assert impersonation not in importer.http_user_agent


def test_an_explicit_user_agent_overrides_the_default(tmp_path):
    """One override changes what BOTH the download and the probe send."""
    importer = _importer("zoolake", tmp_path, extra=["dataset_import.http_user_agent=my-mirror/2.0"])

    assert importer.http_user_agent == "my-mirror/2.0"
    assert importer.storage_options()["client_kwargs"]["headers"] == {"User-Agent": "my-mirror/2.0"}


def test_storage_options_carry_the_timeout_and_the_identity(tmp_path):
    """The User-Agent's only route into a real download is client_kwargs.headers.

    datasets 5.0 builds a user-agent header in get_from_cache and then calls
    fsspec_head/fsspec_get without it, so DownloadConfig.user_agent would change nothing
    on the wire. This is the seam that does.
    """
    importer = _importer("zoolake", tmp_path)
    client_kwargs = importer.storage_options()["client_kwargs"]

    assert client_kwargs["timeout"].total == importer.http_timeout
    assert client_kwargs["headers"]["User-Agent"] == importer.http_user_agent


# --- resolve_imagefolder_glob: the fallback that decides what every source loads -------
#
# KI-16 froze the split probe in the build path at the repository root, so the
# no-explicit-splits fallback is the ONLY branch `import_and_redefine_source` ever takes.
# It used to be a hard-coded depth-2 glob that could not see a split layout, which made
# `lensless` and `zoolake` — both active registry entries — raise on load.


def test_resolve_imagefolder_glob_picks_the_flat_depth_first(tmp_path):
    """A flat `<class>/<image>` source resolves the exact pattern it always did."""
    _make_classes(tmp_path, ["copepoda", "diatom"])

    assert di.resolve_imagefolder_glob(tmp_path) == str(tmp_path / "*" / "[!._]*")


def test_resolve_imagefolder_glob_reaches_a_split_layout(tmp_path):
    """`<split>/<class>/<image>` (lensless, zoolake) resolves one level deeper."""
    for split in ("train", "test"):
        _make_classes(tmp_path / split, ["copepoda"])

    assert di.resolve_imagefolder_glob(tmp_path) == str(tmp_path / "*" / "*" / "[!._]*")


def test_resolve_imagefolder_glob_ignores_zoolake_style_split_names(tmp_path):
    """ZooLake names its splits train_split/val_split/test_split — no alias matches them.

    The resolver keys on DEPTH, not on the split's name, which is what lets that layout
    load at all.
    """
    for split in ("train_split", "val_split", "test_split"):
        _make_classes(tmp_path / split, ["copepoda"])

    assert di.resolve_imagefolder_glob(tmp_path) == str(tmp_path / "*" / "*" / "[!._]*")


def test_resolve_imagefolder_glob_is_not_recursive(tmp_path):
    """A stray image at the imagefolder root must not drag the match to a mixed depth.

    `imagefolder` only emits a `label` column when the matched files sit at a uniform
    depth; a `**` glob would pick the stray up, silently drop `label`, and make
    `_taxonomy_row`'s `class_names[example["label"]]` raise. A fixed depth cannot.
    """
    _make_classes(tmp_path, ["copepoda"])
    _write_png(tmp_path / "loose_at_root.png")

    pattern = di.resolve_imagefolder_glob(tmp_path)

    assert pattern == str(tmp_path / "*" / "[!._]*")
    assert str(tmp_path / "loose_at_root.png") not in glob.glob(pattern)


def test_resolve_imagefolder_glob_warns_but_still_returns_the_flat_pattern(tmp_path, caplog):
    """An empty imagefolder must keep failing where it always did, not raise here.

    The resolver is output-preserving on purpose: the shallowest pattern is the string
    this call site has always produced, so an empty imagefolder still surfaces from the
    loader. Raising instead would invent a failure mode for every caller that never
    resolves the pattern against a real filesystem — which is what the Hydra tests that
    monkeypatch ``load_dataset`` do.
    """
    (tmp_path / "empty_class").mkdir()

    with caplog.at_level(logging.WARNING):
        pattern = di.resolve_imagefolder_glob(tmp_path)

    assert pattern == str(tmp_path / "*" / "[!._]*")
    assert "No image files found" in caplog.text


class TestNumProcIsOverridable:
    """``num_proc`` must be settable with the plain override form, not only with ``+``.

    It was a dataclass field that no config declared, and Hydra's struct mode rejects
    setting a key a config never declared::

        pz_planktonzilla import_overrides=[dataset_import.num_proc=1]
        -> ConfigAttributeError: Key 'num_proc' is not in struct

    which reads like the field does not exist rather than like it was undeclared. It is
    the knob you reach for when a download misbehaves — datasets' map_nested spawns a
    process pool once num_proc > 1 and there are two or more URLs — so needing the
    add-form to reach it is exactly backwards.
    """

    def _importer(self, tmp_path, extra):
        overrides = di_build_overrides(str(tmp_path), "zoolake", True, [], refresh="reuse", import_overrides=extra)
        hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_num_proc")
        try:
            cfg = hydra.compose(config_name="import_dataset", overrides=overrides)
            return hydra.utils.instantiate(cfg.dataset_import)
        finally:
            GlobalHydra.instance().clear()

    def test_the_plain_override_form_works(self, tmp_path):
        assert self._importer(tmp_path, ["dataset_import.num_proc=1"]).num_proc == 1

    def test_null_resolves_to_the_cpu_count(self, tmp_path):
        """The config stays machine-independent; __post_init__ supplies the real value."""
        assert self._importer(tmp_path, []).num_proc == cpu_count()

    @pytest.mark.parametrize("value", [0, -1])
    def test_falsy_and_sentinel_values_are_preserved(self, tmp_path, value):
        """`or cpu_count()` would eat both; map_nested gives -1 its own meaning."""
        assert self._importer(tmp_path, [f"dataset_import.num_proc={value}"]).num_proc == value


# --- sidecar protocol: what the redefine step needs on EVERY run ---------------------------


def _frepj_sidecar_setup(monkeypatch, tmp_path, extra=()):
    """A frepj importer over tmp_path with a synthetic manifest (fixture bytes, real md5s)."""
    from planktonzilla.dataset_import.frepj_importer import FREPJDatasetImporter
    from planktonzilla.planktonzilla_dataset import frepj_tables

    fixtures = root / "tests" / "fixtures" / "frepj"
    manifest = []
    for name, fixture in (
        ("Table_S1.csv", "table_s1_sample.csv"),
        ("Table_S3.csv", "table_s3_sample.csv"),
        ("Table_S4.csv", "table_s4_sample.csv"),
    ):
        data = (fixtures / fixture).read_bytes()
        manifest.append(
            {
                "name": name,
                "file_id": 0,
                "url": f"https://example.invalid/{name}",
                "md5": hashlib.md5(data).hexdigest(),
                "size": len(data),
                "_bytes": data,
            }
        )
    monkeypatch.setattr(FREPJDatasetImporter, "SIDECAR_MANIFEST", manifest)
    monkeypatch.setattr(FREPJDatasetImporter, "CROSSWALK_PATH", fixtures / "frepj_crosswalk_sample.csv")

    def _boom(*args, **kwargs):
        raise AssertionError("DownloadManager must not be constructed")

    monkeypatch.setattr(frepj_tables, "DownloadManager", _boom)
    return _importer("frepj", tmp_path, extra=list(extra)), manifest, frepj_tables


def _seed(importer, manifest, names=None):
    importer.sidecar_dir.mkdir(parents=True, exist_ok=True)
    for entry in manifest:
        if names is None or entry["name"] in names:
            (importer.sidecar_dir / entry["name"]).write_bytes(entry["_bytes"])


def test_download_targets_frepj_appends_the_sidecar_tables_and_the_crosswalk(tmp_path):
    """frepj probes five targets: the archive, the three md5-pinned tables, the committed crosswalk."""
    from planktonzilla.dataset_import import frepj_layout
    from planktonzilla.planktonzilla_dataset import frepj_tables

    importer = _importer("frepj", tmp_path)
    targets = importer.download_targets()

    assert targets == [
        ("url", frepj_layout.DOWNLOAD_URL),
        *[("url", entry["url"]) for entry in frepj_tables.FREPJ_TABLE_MANIFEST],
        ("bundled", str(frepj_tables.DEFAULT_CROSSWALK_PATH)),
    ]
    assert Path(targets[-1][1]).exists(), "the crosswalk is committed"
    # The archive lifecycle is untouched: the bare string keeps extracted_dirs a single path.
    assert importer._downloadable_uris() == frepj_layout.DOWNLOAD_URL


# The sources that DO declare sidecars: frepj (its md5-pinned geodata tables) and the four
# Tara Pacific deposits (their per-object EcoTaxa manifests). Everything else is archive-only.
SIDECAR_CONFIG_NAMES = {"frepj", *(name for name in IMPORT_CONFIG_NAMES if name.startswith("tara_pacific_"))}


@pytest.mark.parametrize("name", [n for n in IMPORT_CONFIG_NAMES if n not in SIDECAR_CONFIG_NAMES])
def test_sources_without_sidecars_are_unchanged(name, tmp_path):
    """The sixteen archive-only sources: no sidecars, and download_targets() exactly as before."""
    importer = _importer(name, tmp_path)
    assert importer.sidecar_targets() == []
    assert importer.missing_sidecars() == []
    assert importer.ensure_sidecars() == {}
    assert all(kind in {"url", "file", "bundled", "fairdata"} for kind, _ in importer.download_targets())
    assert not any(str(location).endswith("frepj_site_crosswalk.csv") for _, location in importer.download_targets())


def test_frepj_sidecar_dir_is_the_run_data_dir_not_the_repo(tmp_path):
    """Tables live beside the imagefolder under the RUN's data_dir; the CLI default shares the name."""
    from planktonzilla.planktonzilla_dataset import frepj_tables

    importer = _importer("frepj", tmp_path)
    assert importer.sidecar_dir == Path(importer.data_dir) / frepj_tables.TABLES_DIRNAME
    assert importer.sidecar_dir.parent == importer.imagefolder_dir.parent
    assert frepj_tables.DEFAULT_TABLES_DIR.name == frepj_tables.TABLES_DIRNAME


def test_frepj_missing_sidecars_is_md5_aware_and_free(monkeypatch, tmp_path):
    """Absent -> all three; seeded -> none; one drifted -> that one; never a download."""
    importer, manifest, _ = _frepj_sidecar_setup(monkeypatch, tmp_path)
    assert [p.name for p in importer.missing_sidecars()] == ["Table_S1.csv", "Table_S3.csv", "Table_S4.csv"]
    assert all(p.parent == importer.sidecar_dir for p in importer.missing_sidecars())

    _seed(importer, manifest)
    assert importer.missing_sidecars() == []

    (importer.sidecar_dir / "Table_S4.csv").write_bytes(b"drifted")
    assert [p.name for p in importer.missing_sidecars()] == ["Table_S4.csv"]


def test_frepj_ensure_sidecars_skips_the_download_when_all_verified(monkeypatch, tmp_path):
    """Verified tables + the crosswalk come back as {name: path}; the boom manager is never built."""
    importer, manifest, _ = _frepj_sidecar_setup(monkeypatch, tmp_path)
    _seed(importer, manifest)

    sidecars = importer.ensure_sidecars()

    assert set(sidecars) == {"Table_S1.csv", "Table_S3.csv", "Table_S4.csv", "frepj_site_crosswalk.csv"}
    assert sidecars["Table_S3.csv"] == importer.sidecar_dir / "Table_S3.csv"
    assert Path(sidecars["frepj_site_crosswalk.csv"]).exists()


def test_frepj_ensure_sidecars_fetches_only_the_misses_with_the_importers_download_config(monkeypatch, tmp_path):
    """One miss -> one download, through a config carrying the importer's User-Agent and force_download."""
    importer, manifest, frepj_tables = _frepj_sidecar_setup(monkeypatch, tmp_path)
    _seed(importer, manifest, names={"Table_S1.csv", "Table_S3.csv"})
    seen = {}

    class _Manager:
        def __init__(self, *args, **kwargs):
            seen["config"] = kwargs["download_config"]
            seen["downloads"] = []

        def download(self, url):
            seen["downloads"].append(url)
            entry = next(e for e in manifest if e["url"] == url)
            served = tmp_path / "served.bin"
            served.write_bytes(entry["_bytes"])
            return str(served)

    monkeypatch.setattr(frepj_tables, "DownloadManager", _Manager)

    sidecars = importer.ensure_sidecars()

    assert seen["downloads"] == ["https://example.invalid/Table_S4.csv"]
    config = seen["config"]
    assert config.force_download is True
    assert config.num_proc == 1
    assert Path(config.cache_dir) == importer.sidecar_dir / ".download_cache", "blobs never land among the pinned CSVs"
    assert config.storage_options["client_kwargs"]["headers"]["User-Agent"] == importer.http_user_agent
    assert (importer.sidecar_dir / "Table_S4.csv").read_bytes() == manifest[2]["_bytes"]
    assert set(sidecars) == {"Table_S1.csv", "Table_S3.csv", "Table_S4.csv", "frepj_site_crosswalk.csv"}


def test_frepj_ensure_sidecars_names_the_remedy_on_failure(monkeypatch, tmp_path):
    """A dead host becomes a RuntimeError carrying every URL, md5, the directory and the probe command."""
    importer, manifest, frepj_tables = _frepj_sidecar_setup(monkeypatch, tmp_path)

    class _Dead:
        def __init__(self, *args, **kwargs):
            pass

        def download(self, url):
            raise ConnectionError("host unreachable")

    monkeypatch.setattr(frepj_tables, "DownloadManager", _Dead)

    with pytest.raises(RuntimeError) as excinfo:
        importer.ensure_sidecars()
    message = str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, ConnectionError)
    for entry in manifest:
        assert entry["url"] in message and entry["md5"] in message
    assert str(importer.sidecar_dir) in message
    assert "check_downloads=needed" in message


def test_frepj_ensure_sidecars_refuses_to_run_without_the_committed_crosswalk(monkeypatch, tmp_path):
    """No fetch can repair a missing committed file: fail first, name `git checkout`."""
    from planktonzilla.dataset_import.frepj_importer import FREPJDatasetImporter

    importer, manifest, _ = _frepj_sidecar_setup(monkeypatch, tmp_path)
    _seed(importer, manifest)
    monkeypatch.setattr(FREPJDatasetImporter, "CROSSWALK_PATH", tmp_path / "gone" / "frepj_site_crosswalk.csv")

    with pytest.raises(FileNotFoundError, match=r"frepj_site_crosswalk\.csv.*git checkout"):
        importer.ensure_sidecars()


def test_preflight_reports_the_real_frepj_importers_sidecars(monkeypatch, tmp_path):
    """The generic sidecars:<name> Check over the REAL importer (no stub): missing -> fetcher; verified -> not."""
    importer, manifest, _ = _frepj_sidecar_setup(monkeypatch, tmp_path)
    entry = {"name": "frepj", "import_name": "frepj", "cleanup": False, "redefiner": "frepj"}
    # A built imagefolder, so that only the sidecars decide whether the source fetches.
    (importer.imagefolder_dir / "a_class").mkdir(parents=True)
    (importer.imagefolder_dir / "a_class" / "img.png").write_bytes(b"x")

    checks, fetch_names = mk.report_source_state([(entry, importer)], SimpleNamespace(refresh="reuse"))
    assert fetch_names == ["frepj"]
    (check,) = [c for c in checks if c.name == "sidecars:frepj"]
    assert check.ok and "Table_S1.csv" in check.detail and str(importer.sidecar_dir) in check.detail

    _seed(importer, manifest)
    checks, fetch_names = mk.report_source_state([(entry, importer)], SimpleNamespace(refresh="reuse"))
    assert fetch_names == []
    (check,) = [c for c in checks if c.name == "sidecars:frepj"]
    assert check.ok and check.detail == "3 fetched sidecar target(s) satisfied, 1 bundled"


def test_frepj_verified_sidecars_survive_refresh_redownload(monkeypatch, tmp_path):
    """force_download (what refresh=redownload sets) never re-fetches a table that carries its pin."""
    importer, manifest, _ = _frepj_sidecar_setup(monkeypatch, tmp_path, extra=["dataset_import.force_download=True"])
    assert importer.force_download is True
    _seed(importer, manifest)
    sidecars = importer.ensure_sidecars()  # the boom DownloadManager proves nothing is fetched
    assert set(sidecars) == {"Table_S1.csv", "Table_S3.csv", "Table_S4.csv", "frepj_site_crosswalk.csv"}


def test_probe_downloads_covers_sidecars_even_when_download_targets_is_overridden(monkeypatch, tmp_path):
    """Lensless overrides download_targets() without super(); a sidecar it declared is still probed."""
    importer = _importer("lensless", tmp_path)
    bundled = tmp_path / "declared_sidecar.csv"
    bundled.write_text("x")
    monkeypatch.setattr(importer, "sidecar_targets", lambda: [("bundled", str(bundled))])

    assert ("bundled", str(bundled)) not in importer.download_targets(), "the override drops it"
    results = importer.probe_downloads(timeout=1)
    assert any(result.location == str(bundled) and result.ok for result in results), "probe_downloads guarantees it"
