"""Regression tests for PlanktonSet-1, whose download endpoint is actively hostile.

`planktonset1.0` failed run after run, and for reasons that were invisible from the logs.
Its `download_uris` is not a stored file but NCEI's Archive Management System *generator*,
which tars the accession on demand. Measured against the live service on 2026-08-27:

  - ~22 s to first byte, then ~0.6 MB/s — about an hour for the whole archive;
  - `Range` IGNORED (a ranged GET answers 200, not 206), so nothing can resume it;
  - `Transfer-Encoding: chunked` with no `Content-Length`, so a short read cannot be
    caught by comparing sizes;
  - a sustained `503` when busy, hours after it had served 57 MB happily.

Meanwhile `datasets` never implemented the `resume_download`/`max_retries` this project
was passing it, and its HEAD-then-GET probing made the server build the tarball two or
three times per attempt. So: an hour-long, unresumable, unverified, triple-built download.

`_fetch_archive_verified` replaces that with one request per attempt, a gzip-framing check
that catches truncation even with no declared size, and retries that actually happen. The
other half of the fix is that the class tree is now LOCATED rather than walked to via a
hard-coded path containing the accession version.
"""

import gzip
import hashlib
import io
import re
import tarfile
from pathlib import Path

import pyrootutils
import pytest

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

import hydra
from hydra.core.global_hydra import GlobalHydra

import planktonzilla.dataset_import.dataset_importer as di

pytestmark = pytest.mark.usefixtures("no_metadata_probes")


def _importer(tmp_path, extra=()):
    """Instantiate the real planktonset1 config against a temporary data_dir.

    ``raw_files_from=origin`` unless ``extra`` says otherwise: this file is about the
    mirror and NCEI routes, which are the whole of the download under ``origin`` and
    what follows the Hub backup under the config's default. The backup coming
    first is pinned in tests/test_backup_route.py.
    """
    GlobalHydra.instance().clear()
    hydra.initialize(config_path="../configs", version_base="1.3", job_name="test_planktonset1")
    cfg = hydra.compose(
        config_name="import_dataset",
        overrides=[
            "dataset_import=planktonset1",
            "dataset_import.push_to_hub=False",
            "dataset_import.show_progress=False",
            f"paths.data_dir={tmp_path}",
            f"dataset_import.data_dir={tmp_path}",
            "dataset_import.raw_files_from=origin",
            *extra,
        ],
    )
    importer = hydra.utils.instantiate(cfg.dataset_import)
    GlobalHydra.instance().clear()
    return importer


class _Streamed:
    """A streaming requests response. ``declared=None`` omits Content-Length entirely.

    Omitting it is the case that matters: the real endpoint sends chunked with no length,
    which is precisely why a size comparison cannot be the truncation check.
    """

    def __init__(self, chunks, declared=None):
        self._chunks = chunks
        self.headers = {} if declared is None else {"Content-Length": str(declared)}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size=None):
        yield from self._chunks


def _expect_shape(monkeypatch, *, classes, files, size):
    """Shrink the accession's expected shape to a fixture's, for one test."""
    monkeypatch.setattr(di.PlanktonSet1DatasetImporter, "EXPECTED_CLASSES", classes)
    monkeypatch.setattr(di.PlanktonSet1DatasetImporter, "EXPECTED_FILES", files)
    monkeypatch.setattr(di.PlanktonSet1DatasetImporter, "EXPECTED_BYTES", size)


def _targz_bytes(names=("FINAL_Plankton_Segments_12082014/acantharia_protist/0.jpg",)) -> bytes:
    """A real, well-formed .tar.gz — so the gzip check passes for the right reason."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for name in names:
            info = tarfile.TarInfo(name)
            info.size = 4
            tar.addfile(info, io.BytesIO(b"data"))
    return gzip.compress(raw.getvalue())


def test_fetch_archive_verified_accepts_a_whole_archive_and_reuses_it(tmp_path, monkeypatch):
    """One request per attempt, atomic rename, and a second call re-fetches nothing."""
    importer = _importer(tmp_path)
    payload = _targz_bytes()
    calls = []

    def _fake_get(url, **kwargs):
        calls.append((url, kwargs["headers"]["User-Agent"]))
        # Chunked and sizeless, exactly like the real endpoint.
        return _Streamed([payload[:20], payload[20:]])

    monkeypatch.setattr(di.requests, "get", _fake_get)

    target = importer.raw_dir / "0127422.2.3.tar.gz"
    got = importer._fetch_archive_verified("https://example.invalid/a.tar.gz", target)

    assert got.read_bytes() == payload
    assert not list(got.parent.glob("*.part")), "the partial must not survive"
    assert len(calls) == 1, "the DownloadManager's HEAD-then-GET is what we are avoiding"
    assert calls[0][1] == importer.http_user_agent, "identify as this project, as the probe does"

    assert importer._fetch_archive_verified("https://example.invalid/a.tar.gz", target) == got
    assert len(calls) == 1, "an archive already on disk is not re-fetched"


def test_fetch_archive_verified_catches_a_truncated_stream_with_no_content_length(tmp_path, monkeypatch):
    """The failure the endpoint makes undetectable by size, caught by gzip framing.

    A cut-short body is still a *clean* HTTP response, and with no Content-Length there is
    nothing to compare against — so without this the short archive is renamed into place
    and surfaces hours later as a corrupt extraction or a silently short dataset.
    """
    importer = _importer(tmp_path)
    truncated = _targz_bytes()[:40]
    attempts = []

    def _fake_get(url, **kwargs):
        attempts.append(url)
        return _Streamed([truncated])

    monkeypatch.setattr(di.requests, "get", _fake_get)
    monkeypatch.setattr(di.time, "sleep", lambda seconds: None)

    with pytest.raises(RuntimeError, match="after 3 attempts"):
        importer._fetch_archive_verified("https://example.invalid/a.tar.gz", importer.raw_dir / "0127422.2.3.tar.gz")

    assert len(attempts) == 3, "an unresumable download is retried from the start, not resumed"
    assert not list(importer.raw_dir.glob("*")), "nothing is left that a later run could mistake for the archive"


def test_fetch_archive_verified_retries_a_transient_failure(tmp_path, monkeypatch):
    """503 is what the live endpoint returns when busy, and it clears on its own."""
    importer = _importer(tmp_path)
    payload = _targz_bytes()
    calls = []

    def _fake_get(url, **kwargs):
        calls.append(url)
        if len(calls) < 3:
            raise di.requests.ConnectionError("503 Service Unavailable")
        return _Streamed([payload])

    monkeypatch.setattr(di.requests, "get", _fake_get)
    monkeypatch.setattr(di.time, "sleep", lambda seconds: None)

    got = importer._fetch_archive_verified("https://example.invalid/a.tar.gz", importer.raw_dir / "0127422.2.3.tar.gz")

    assert got.read_bytes() == payload
    assert len(calls) == 3, "the retry loop lives here because datasets' max_retries is inert"


def test_segments_root_is_found_even_when_the_accession_version_changes(tmp_path):
    """The latent silent-empty bug: the old path pinned the accession VERSION.

    It walked `0127422/2.3/data/0-data/FINAL_Plankton_Segments_12082014`. Upstream already
    publishes 1.1, 2.2 and 2.3, so a 2.4 re-release would have made `.glob` match nothing
    — no error, just an empty imagefolder — which is exactly how whoi and SYKE ZooScan
    failed. The tree is located now, so a version bump is survivable.
    """
    importer = _importer(tmp_path)
    extracted = tmp_path / "extracted"
    moved = extracted / "0127422" / "2.9" / "data" / "0-data" / "FINAL_Plankton_Segments_20990101"
    (moved / "acantharia_protist").mkdir(parents=True)
    (moved / "acantharia_protist" / "0.jpg").write_bytes(b"x")
    importer.extracted_dirs = str(extracted)

    assert importer._segments_root() == moved


def test_prepare_imagefolder_copies_the_class_folders_it_locates(tmp_path, monkeypatch):
    """End to end over a fake extraction, including the macOS junk the archive carries."""
    importer = _importer(tmp_path)
    # The fixture's own shape, so the content check passes for the right reason: two
    # classes, one 1-byte image each, junk not counted.
    _expect_shape(monkeypatch, classes=2, files=2, size=2)
    extracted = tmp_path / "extracted"
    segments = extracted / "0127422" / "2.3" / "data" / "0-data" / "FINAL_Plankton_Segments_12082014"
    for klass in ("acantharia_protist", "amphipods"):
        (segments / klass).mkdir(parents=True)
        (segments / klass / "0.jpg").write_bytes(b"x")
        (segments / klass / "._0.jpg").write_bytes(b"appledouble junk, neither counted nor copied")
    (segments / ".DS_Store").write_bytes(b"junk")
    (segments / "._hidden").mkdir()

    importer.extracted_dirs = str(extracted)
    importer.imagefolder_dir.mkdir(parents=True, exist_ok=True)
    importer._prepare_imagefolder()

    copied = sorted(p.name for p in importer.imagefolder_dir.iterdir())
    assert copied == ["acantharia_protist", "amphipods"], "dotfile and macOS entries are skipped"
    assert (importer.imagefolder_dir / "amphipods" / "0.jpg").exists()


def test_giving_up_names_the_static_mirror_as_the_way_out(tmp_path, monkeypatch):
    """When the generator is down the mirror is the only route, so the failure must say so.

    `manual_download_instructions()` deliberately stays silent unless a manual archive is
    already configured AND missing, so on this source it returns "" — silent at exactly the
    moment the fallback is worth knowing. The give-up message therefore carries the hint
    itself, rather than sending the reader back to the AMS page that just failed them.
    """
    importer = _importer(tmp_path)

    assert "ftp-oceans.ncei.noaa.gov" in importer.manual_download_url
    assert "arc0075" in importer.manual_download_url
    assert "FINAL_Plankton_Segments" in importer.manual_download_notes

    monkeypatch.setattr(di.requests, "get", lambda url, **kw: (_ for _ in ()).throw(di.requests.ConnectionError("503")))
    monkeypatch.setattr(di.time, "sleep", lambda seconds: None)

    with pytest.raises(RuntimeError) as excinfo:
        importer._fetch_archive_verified("https://example.invalid/a.tar.gz", importer.raw_dir / "0127422.2.3.tar.gz")

    message = str(excinfo.value)
    assert "ftp-oceans.ncei.noaa.gov" in message, "name the fallback route at the moment it is needed"
    assert "manual_download_local_file_names" in message, "and how to hand the result back"
    # This importer runs under raw_files_from=origin: the Hub was asked nothing, and the message must not say it was.
    assert importer.backup is None
    assert "The import tries the Hub backup first" not in message
    assert "huggingface.co" not in message


def test_the_notes_say_under_which_setting_each_route_is_tried(tmp_path):
    """The notes end the error of a failed download in EVERY mode, so they claim no route a mode leaves out.

    They used to open with "The import tries the Hub backup first" and to ask whether
    huggingface.co is reachable. Under ``raw_files_from=origin`` the backup is never
    asked, and with no mirror pinned nothing contacts that host at all.
    """
    routes = " ".join(_importer(tmp_path).manual_download_notes.split("\n\n", 1)[0].split())

    # Wherever the backup is named, the settings that use it are named in the same sentence.
    about_the_backup = [sentence for sentence in routes.split(". ") if "Hub backup" in sentence]
    assert about_the_backup
    for sentence in about_the_backup:
        assert "raw_files_from=backup (the default) and backup_only" in sentence
    assert "except under backup_only" in routes
    assert "archive_mirrors" in routes and "AMS download endpoint" in routes
    assert "raw_files_from=origin" in routes
    # The network is asked about without naming a host that a mode may never have contacted.
    assert "network problem on this machine" in routes
    assert "huggingface.co" not in routes


# --- The pinned mirror (KI-30): the first route, verified byte for byte ----------------

_MIRROR_URL = "https://mirror.invalid/datasets/org/repo/resolve/0123abc/0127422.2.3.tar.gz"


def _mirror(payload: bytes, url: str = _MIRROR_URL) -> dict:
    return {"url": url, "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}


def _same_size_other_bytes(payload: bytes) -> bytes:
    """A valid .tar.gz of the same size and content as ``payload``, with other bytes.

    One bit of the gzip header's MTIME field flipped: no checksum covers it, so the
    framing check passes and only the sha256 pin can tell the two apart.
    """
    return payload[:4] + bytes([payload[4] ^ 0x01]) + payload[5:]


def _with_mirrors(importer, *entries):
    """Pin ``entries`` on an already-built importer, as __post_init__ would have."""
    importer.archive_mirrors = di.parse_archive_mirrors(list(entries))
    return importer


def test_parse_archive_mirrors_accepts_a_pinned_entry_and_nothing_less():
    """A mirror without its pins is refused, not tried: the pins are the point."""
    payload = _targz_bytes()
    (mirror,) = di.parse_archive_mirrors([_mirror(payload)])
    assert mirror == di.ArchiveMirror(_MIRROR_URL, hashlib.sha256(payload).hexdigest(), len(payload))
    assert mirror.filename == "0127422.2.3.tar.gz"

    assert di.parse_archive_mirrors(None) == []
    assert di.parse_archive_mirrors([]) == []

    good = _mirror(payload)
    for broken, field in [
        ({k: v for k, v in good.items() if k != "sha256"}, "archive_mirrors[0] must be a mapping"),
        ({**good, "url": "ftp://mirror.invalid/a.tar.gz"}, "url must be an http"),
        ({**good, "url": "https://mirror.invalid/a.zip"}, "must name a .tar.gz"),
        ({**good, "sha256": "ABC"}, "sha256 must be 64 lowercase hex"),
        ({**good, "sha256": good["sha256"].upper()}, "sha256 must be 64 lowercase hex"),
        ({**good, "size": 0}, "size must be a positive"),
        ({**good, "size": True}, "size must be a positive"),
        ({**good, "size": "91292764"}, "size must be a positive"),
    ]:
        with pytest.raises(ValueError, match=re.escape(field)):
            di.parse_archive_mirrors([broken])


def test_the_config_route_parses_mirrors_from_hydra_and_ships_them_empty(tmp_path):
    """Hydra hands a ListConfig of DictConfigs, not dicts; the parser must take those.

    The shipped config carries no mirror until a copy is uploaded and pinned, so the import
    behaves exactly as before: the NCEI generator, then the manual route.
    """
    assert _importer(tmp_path).archive_mirrors == []

    sha = "a" * 64
    importer = _importer(
        tmp_path,
        extra=[f"dataset_import.archive_mirrors=[{{url:'{_MIRROR_URL}',sha256:'{sha}',size:91292764}}]"],
    )
    assert importer.archive_mirrors == [di.ArchiveMirror(_MIRROR_URL, sha, 91292764)]


def test_an_importer_that_ignores_mirrors_refuses_them(tmp_path):
    """Silently ignored, a mirror would show in the pre-flight and never be downloaded."""
    with pytest.raises(ValueError, match="does not download from archive_mirrors"):
        di.ZooLakeDatasetImporter(data_dir=tmp_path, archive_mirrors=[_mirror(_targz_bytes())])


def test_a_pinned_download_is_accepted_only_as_the_pinned_bytes_and_reused_only_while_it_still_is(tmp_path, monkeypatch):
    """The checksum is checked on the way in, and again before a copy on disk is reused."""
    importer = _importer(tmp_path)
    payload = _targz_bytes()
    pins = _mirror(payload)
    calls = []

    def _fake_get(url, **kwargs):
        calls.append(url)
        return _Streamed([payload[:30], payload[30:]], declared=len(payload))

    monkeypatch.setattr(di.requests, "get", _fake_get)
    target = importer.raw_dir / "mirror" / "x" / "0127422.2.3.tar.gz"

    got = importer._fetch_archive_verified(_MIRROR_URL, target, sha256=pins["sha256"], size=pins["size"])
    assert got.read_bytes() == payload
    assert len(calls) == 1

    importer._fetch_archive_verified(_MIRROR_URL, target, sha256=pins["sha256"], size=pins["size"])
    assert len(calls) == 1, "a copy that still matches its pins is reused"

    target.write_bytes(_same_size_other_bytes(payload))
    importer._fetch_archive_verified(_MIRROR_URL, target, sha256=pins["sha256"], size=pins["size"])
    assert len(calls) == 2, "a copy that no longer matches is fetched again, not trusted"
    assert target.read_bytes() == payload


@pytest.mark.parametrize(
    "served, declared, reason",
    [
        ("other", "pinned", "sha256 .* is not the pinned"),
        ("pinned", "other", "the server declares"),
        ("longer", None, "the body runs past the pinned"),
    ],
)
def test_bytes_other_than_the_pinned_ones_are_refused_once_not_retried(tmp_path, monkeypatch, served, declared, reason):
    """The server answered in full with another file; asking twice more would get it twice more.

    Three ways to tell: the checksum (same size, other bytes), a declared Content-Length
    other than the pin (refused before the body is read), and a body that runs past it.
    """
    importer = _importer(tmp_path)
    payload = _targz_bytes()
    other = _same_size_other_bytes(payload)
    body = {"other": other, "pinned": payload, "longer": payload + b"trailing"}[served]
    length = {"pinned": len(payload), "other": len(payload) + 1, None: None}[declared]
    calls = []

    def _fake_get(url, **kwargs):
        calls.append(url)
        return _Streamed([body], declared=length)

    monkeypatch.setattr(di.requests, "get", _fake_get)
    monkeypatch.setattr(di.time, "sleep", lambda seconds: pytest.fail("a pin mismatch must not wait to retry"))
    pins = _mirror(payload)

    with pytest.raises(RuntimeError, match=f"after 1 attempt\\. Last failure: ArchivePinMismatchError: {reason}"):
        importer._fetch_archive_verified(
            _MIRROR_URL, importer.raw_dir / "0127422.2.3.tar.gz", sha256=pins["sha256"], size=pins["size"]
        )
    assert len(calls) == 1
    assert not list(importer.raw_dir.glob("*.tar.gz*")), "nothing a later run could mistake for the archive"


def test_a_body_short_of_the_pinned_size_is_a_truncation_and_is_retried(tmp_path, monkeypatch):
    """Short is not 'another file': it is the transfer that stopped, which a retry fixes."""
    importer = _importer(tmp_path)
    payload = _targz_bytes()
    calls = []

    def _fake_get(url, **kwargs):
        calls.append(url)
        return _Streamed([payload[:40]] if len(calls) < 3 else [payload])

    monkeypatch.setattr(di.requests, "get", _fake_get)
    monkeypatch.setattr(di.time, "sleep", lambda seconds: None)
    pins = _mirror(payload)

    got = importer._fetch_archive_verified(
        _MIRROR_URL, importer.raw_dir / "0127422.2.3.tar.gz", sha256=pins["sha256"], size=pins["size"]
    )
    assert got.read_bytes() == payload
    assert len(calls) == 3


class _Routes:
    """``requests.get`` double answering per URL: bytes, or an exception to raise."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append(url)
        answer = self.answers[url]
        if isinstance(answer, Exception):
            raise answer
        return _Streamed([answer])


def _ncei(importer) -> str:
    return importer.download_uris


def test_the_mirror_is_tried_first_and_ncei_is_never_asked(tmp_path, monkeypatch):
    """With a pinned copy that serves its bytes, the generator leaves the critical path."""
    importer = _importer(tmp_path)
    payload = _targz_bytes()
    _with_mirrors(importer, _mirror(payload))
    routes = _Routes({_MIRROR_URL: payload, _ncei(importer): AssertionError("NCEI must not be asked")})
    monkeypatch.setattr(di.requests, "get", routes)

    importer._download_and_extract()

    assert routes.calls == [_MIRROR_URL]
    archive = Path(importer.manual_download_local_file_names)
    assert archive.parent == importer.raw_dir / "mirror" / hashlib.sha256(payload).hexdigest()[:16], (
        "the pin is in the path, so a new pin can never reuse the old archive's extraction"
    )
    extracted = Path(importer.extracted_dirs)
    assert (extracted / "FINAL_Plankton_Segments_12082014" / "acantharia_protist" / "0.jpg").read_bytes() == b"data"


def test_a_mirror_serving_other_bytes_falls_back_to_ncei(tmp_path, monkeypatch):
    """A wrong checksum is the mirror's failure, not the import's: the next route is tried."""
    importer = _importer(tmp_path)
    payload = _targz_bytes()
    _with_mirrors(importer, _mirror(payload))
    routes = _Routes({_MIRROR_URL: _same_size_other_bytes(payload), _ncei(importer): payload})
    monkeypatch.setattr(di.requests, "get", routes)
    monkeypatch.setattr(di.time, "sleep", lambda seconds: None)

    importer._download_and_extract()

    assert routes.calls == [_MIRROR_URL, _ncei(importer)]
    assert Path(importer.manual_download_local_file_names) == importer.raw_dir / "0127422.2.3.tar.gz"


def test_when_every_route_fails_the_error_names_each_of_them(tmp_path, monkeypatch):
    """One message with the mirror's failure, NCEI's, and the manual way out."""
    importer = _importer(tmp_path)
    payload = _targz_bytes()
    _with_mirrors(importer, _mirror(payload))
    down = di.requests.ConnectionError("503 Service Unavailable")
    monkeypatch.setattr(di.requests, "get", _Routes({_MIRROR_URL: down, _ncei(importer): down}))
    monkeypatch.setattr(di.time, "sleep", lambda seconds: None)

    with pytest.raises(RuntimeError) as excinfo:
        importer._download_and_extract()

    message = str(excinfo.value)
    assert _ncei(importer) in message
    assert "The pinned mirror(s) were tried first and failed too" in message
    assert _MIRROR_URL in message
    assert message.count("A copy can be obtained by hand from: ftp://ftp-oceans.ncei.noaa.gov") == 1, (
        "the manual route, once: not repeated for every route that failed on the way"
    )


def test_a_hand_downloaded_archive_still_shadows_every_url(tmp_path, monkeypatch):
    """The manual file wins over mirror and generator alike, as everywhere else."""
    payload = _targz_bytes()
    manual = tmp_path / "hand" / "0127422.2.3.tar.gz"
    manual.parent.mkdir()
    manual.write_bytes(payload)
    importer = _importer(tmp_path, extra=[f"dataset_import.manual_download_local_file_names={manual}"])
    _with_mirrors(importer, _mirror(payload))
    monkeypatch.setattr(di.requests, "get", lambda url, **kw: pytest.fail(f"no URL may be fetched, got {url}"))

    importer._download_and_extract()

    assert Path(importer.extracted_dirs).is_dir()
    assert importer.download_targets() == [("file", str(manual))]


# --- The pre-flight judges the routes as alternatives, as the download does ------------


class _Response:
    def __init__(self, status_code=200, headers=None):
        self.status_code = status_code
        self.headers = headers or {}
        self.ok = 200 <= status_code < 400

    def close(self):
        return None


class _ProbeSession:
    """``requests``-shaped double: one answer (or exception) per URL, for HEAD and GET alike."""

    def __init__(self, answers):
        self.answers = answers

    def _answer(self, url):
        answer = self.answers[url]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def head(self, url, **kwargs):
        return self._answer(url)

    def get(self, url, **kwargs):
        return self._answer(url)


def _served(size):
    return _Response(200, {"Content-Type": "application/gzip", "Content-Length": str(size)})


def test_probe_archive_mirror_checks_the_pinned_size_without_downloading():
    """A different size means the URL serves a different file: refused before any download."""
    mirror = di.ArchiveMirror(_MIRROR_URL, "a" * 64, 1000)

    ok = di.probe_archive_mirror(mirror, session=_ProbeSession({_MIRROR_URL: _served(1000)}))
    assert (ok.kind, ok.ok, ok.size) == ("mirror", True, 1000)

    moved = di.probe_archive_mirror(mirror, session=_ProbeSession({_MIRROR_URL: _served(999)}))
    assert not moved.ok
    assert "no longer serves the pinned archive" in moved.detail

    for status in (401, 404):
        gated = di.probe_archive_mirror(mirror, session=_ProbeSession({_MIRROR_URL: _Response(status)}))
        assert not gated.ok
        assert gated.detail.startswith(f"HTTP {status}")
        assert "public and ungated" in gated.detail
        assert "User-Agent" not in gated.detail, "the generic blocked-host hint does not apply to the Hub"


def test_preflight_passes_on_the_mirror_while_ncei_is_down_and_says_so(tmp_path):
    """NCEI's outage is a warning while the mirror serves the archive, not a blocking failure."""
    importer = _with_mirrors(_importer(tmp_path), {"url": _MIRROR_URL, "sha256": "a" * 64, "size": 1000})
    down = di.requests.ReadTimeout("read timed out")

    results = importer.probe_downloads(session=_ProbeSession({_MIRROR_URL: _served(1000), _ncei(importer): down}))

    assert [r.kind for r in results] == ["mirror", "url"]
    assert all(r.ok for r in results)
    assert results[0].size == 1000 and results[0].warning is None
    assert results[1].size is None, "a route the run will not take adds nothing to the disk estimate"
    assert "only needed if" in results[1].warning and _MIRROR_URL in results[1].warning


def test_preflight_falls_back_to_ncei_when_the_mirror_is_down(tmp_path):
    """The reverse: a broken mirror is a warning while NCEI would serve the run."""
    importer = _with_mirrors(_importer(tmp_path), {"url": _MIRROR_URL, "sha256": "a" * 64, "size": 1000})
    ncei = _Response(200, {"Content-Type": "application/x-gzip"})

    results = importer.probe_downloads(session=_ProbeSession({_MIRROR_URL: _Response(404), _ncei(importer): ncei}))

    assert all(r.ok for r in results)
    assert "a real run moves on to" in results[0].warning and _ncei(importer) in results[0].warning
    assert "disclosed no size" in results[1].warning, "the route taken keeps its own warnings"


def test_preflight_blocks_when_every_route_is_down(tmp_path):
    """Only when no route works does the source fail, with every reason intact."""
    importer = _with_mirrors(_importer(tmp_path), {"url": _MIRROR_URL, "sha256": "a" * 64, "size": 1000})
    down = di.requests.ConnectionError("unreachable")

    results = importer.probe_downloads(session=_ProbeSession({_MIRROR_URL: down, _ncei(importer): down}))

    assert [r.ok for r in results] == [False, False]


# --- The content check: the accession's shape, on every route, before any copy ----------


def _segments(tmp_path, layout) -> Path:
    """A fake FINAL_Plankton_Segments tree: {class: {file: bytes}}."""
    root = tmp_path / "extracted" / "FINAL_Plankton_Segments_12082014"
    for klass, files in layout.items():
        (root / klass).mkdir(parents=True)
        for name, data in files.items():
            (root / klass / name).write_bytes(data)
    return root


def test_a_short_tree_stops_the_import_before_anything_is_copied(tmp_path, monkeypatch):
    """A short archive used to become a short dataset; now it becomes an error."""
    importer = _importer(tmp_path)
    _expect_shape(monkeypatch, classes=2, files=3, size=3)
    _segments(tmp_path, {"amphipods": {"0.jpg": b"x"}, "copepod_calanoid": {"0.jpg": b"x"}})  # one image short
    importer.extracted_dirs = str(tmp_path / "extracted")
    importer.imagefolder_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(
        RuntimeError, match=re.escape("holds 2 classes / 2 files / 2 bytes, but accession 0127422 v2.3 has 2 / 3 / 3")
    ):
        importer._prepare_imagefolder()
    assert not any(importer.imagefolder_dir.iterdir()), "nothing copied: a later run would reuse it unchecked"
    assert (tmp_path / "extracted").is_dir(), "a directory outside raw_dir is never removed"


def test_a_failed_check_discards_the_extraction_so_the_next_run_extracts_again(tmp_path, monkeypatch):
    """datasets reuses any non-empty extraction at the archive's path, cut short or not.

    An extraction interrupted by a killed run would fail the check on every run after it,
    however good the archive, and deleting the archive would not help: the re-downloaded
    copy lands at the same path and gets the same stale extraction. So the check removes it.
    """
    importer = _importer(tmp_path)
    _expect_shape(monkeypatch, classes=2, files=3, size=3)
    extracted = importer.raw_dir / "extracted" / "0123abcd"
    _segments(extracted, {"amphipods": {"0.jpg": b"x"}})
    importer.extracted_dirs = str(extracted / "extracted")

    with pytest.raises(RuntimeError, match="was removed, so the next run extracts the archive again"):
        importer._verify_class_tree(importer._segments_root())
    assert not (extracted / "extracted").exists()
    assert importer.raw_dir.is_dir(), "only the extraction, never raw_dir itself"


def test_the_tree_digest_catches_an_image_moved_to_another_class(tmp_path, monkeypatch):
    """Same counts, same bytes, different labels: only the digest can see it."""
    importer = _importer(tmp_path)
    _expect_shape(monkeypatch, classes=2, files=2, size=2)
    published = _segments(tmp_path / "published", {"amphipods": {"0.jpg": b"a"}, "copepod_calanoid": {"1.jpg": b"b"}})
    digest = di.class_tree_digest(di.class_tree_files(published))
    monkeypatch.setattr(di.PlanktonSet1DatasetImporter, "EXPECTED_TREE_SHA256", digest)

    relabeled = _segments(tmp_path / "relabeled", {"amphipods": {"1.jpg": b"b"}, "copepod_calanoid": {"0.jpg": b"a"}})
    with pytest.raises(RuntimeError, match="right counts but tree digest"):
        importer._verify_class_tree(relabeled)

    importer._verify_class_tree(published)  # the published tree itself passes


def test_class_tree_files_and_digest_ignore_junk_and_wrapping(tmp_path):
    """Dot-files are neither counted nor hashed, and the folders around the tree do not matter."""
    tree = {"amphipods": {"0.jpg": b"a"}, "copepod_calanoid": {"1.jpg": b"b"}}
    clean = _segments(tmp_path / "clean", tree)
    junky = _segments(tmp_path / "junky" / "0127422" / "2.3", tree)
    (junky / ".DS_Store").write_bytes(b"junk")
    (junky / "amphipods" / "._0.jpg").write_bytes(b"appledouble")
    (junky / ".hidden_class").mkdir()
    (junky / ".hidden_class" / "2.jpg").write_bytes(b"c")

    assert [relative for relative, _ in di.class_tree_files(junky)] == ["amphipods/0.jpg", "copepod_calanoid/1.jpg"]
    assert di.class_tree_digest(di.class_tree_files(junky)) == di.class_tree_digest(di.class_tree_files(clean))
