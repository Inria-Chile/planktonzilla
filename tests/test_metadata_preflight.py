"""
(c) Inria

Network-free tests of what the pre-flight and the import do about metadata: the
``metadata_urls`` of an importer are probed beside its raw files, once and without a size,
and ``import_dataset`` extracts the metadata while the raw files are still there.
"""

import datasets
from PIL import Image as PILImage

from planktonzilla.dataset_import import dataset_importer as di
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk

ARCHIVE = "https://publisher.example/archive.zip"
TABLE = "https://publisher.example/table.csv"


class _Source(di.DatasetImporter):
    metadata_urls = (ARCHIVE, TABLE)

    def extract_metadata(self, context):
        return ()

    def _prepare_imagefolder(self):
        raise AssertionError("the imagefolder is already there")


def _source(tmp_path, **settings):
    return _Source(
        data_dir=tmp_path,
        hf_dataset_name="x",
        push_to_hub=False,
        show_progress=False,
        download_uris=ARCHIVE,
        raw_files_from="origin",
        force_imagefolder_preparation=False,
        **settings,
    )


def _publishers(monkeypatch, down=()):
    asked = []

    def probe(url, **kwargs):
        asked.append(url)
        ok = url not in down
        return di.ProbeResult(kind="url", location=url, ok=ok, detail="HTTP 200" if ok else "HTTP 503", size=100)

    monkeypatch.setattr(di, "probe_url", probe)
    return asked


def _check(source):
    checks, total = mk.check_source_downloads([({"name": "x"}, source)], {"x"}, scope="all", timeout=5)
    check = next(check for check in checks if check.name == "download:x")  # its warnings follow it
    return check, total


def test_metadata_urls_are_probed_once_and_add_nothing_to_the_disk_estimate(tmp_path, monkeypatch):
    asked = _publishers(monkeypatch)

    results = _source(tmp_path).probe_downloads(timeout=5)

    assert asked == [ARCHIVE, TABLE], "a metadata URL that is also a download target is asked about once"
    assert [(result.kind, result.location, result.size) for result in results] == [
        ("url", ARCHIVE, 100),
        ("metadata", TABLE, None),
    ]
    check, total = _check(_source(tmp_path))
    assert check.ok and check.detail.startswith("1 target(s) reachable") and total == 100


def test_a_metadata_url_that_is_down_blocks_until_the_table_is_on_disk(tmp_path, monkeypatch):
    _publishers(monkeypatch, down={TABLE})

    check, _ = _check(_source(tmp_path))
    assert not check.ok and check.blocking and TABLE in check.detail

    source = _source(tmp_path)
    source.metadata_table_path.parent.mkdir(parents=True)
    source.metadata_table_path.write_bytes(b"")
    check, _ = _check(source)
    assert check.ok


def test_raw_files_from_does_not_govern_the_metadata_urls(tmp_path, monkeypatch):
    asked = _publishers(monkeypatch)
    source = _source(tmp_path)
    source.raw_files_from = "backup_only"

    source.probe_downloads(timeout=5)

    assert asked == [TABLE]


def test_import_dataset_extracts_the_metadata_before_cleaning_up(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets.config, "HF_HUB_OFFLINE", True)
    source = _source(tmp_path)
    image = source.imagefolder_dir / "copepoda" / "a.png"
    image.parent.mkdir(parents=True)
    PILImage.new("RGB", (8, 8)).save(image)
    order = []
    monkeypatch.setattr(source, "imagefolder_is_complete", lambda: True)
    monkeypatch.setattr(source, "ensure_metadata", lambda **kwargs: order.append("metadata"))
    monkeypatch.setattr(source, "cleanup", lambda: order.append("cleanup"))

    source.import_dataset()

    assert order == ["metadata", "cleanup"]


def test_a_metadata_url_is_given_longer_than_a_short_check_timeout(tmp_path, monkeypatch):
    waited = {}

    def probe(url, *, timeout, **kwargs):
        waited[url] = timeout
        return di.ProbeResult(kind="url", location=url, ok=True, detail="HTTP 200", size=100)

    monkeypatch.setattr(di, "probe_url", probe)

    _source(tmp_path).probe_downloads(timeout=5)

    assert waited == {ARCHIVE: 5, TABLE: di.METADATA_PROBE_TIMEOUT}


def test_an_outage_line_of_the_backup_keeps_its_kind_among_the_metadata_probes(tmp_path, monkeypatch):
    source = _source(tmp_path)
    outage = di.ProbeResult(kind="backup", location="https://huggingface.co/datasets/o/r", ok=True, detail="down", warning="x")
    fallback = di.ProbeResult(kind="url", location=TABLE, ok=True, detail="HTTP 200", size=100)
    monkeypatch.setattr(source, "backup_entry_for", lambda url: object())
    monkeypatch.setattr(source, "backup_target", lambda entry: ("backup", "pinned"))
    monkeypatch.setattr(source, "_probe_with_backup", lambda targets, **kwargs: [outage, fallback])

    results = source._probe_metadata_urls({ARCHIVE}, timeout=5, session=None)

    assert [(result.kind, result.size) for result in results] == [("backup", None), ("metadata", None)]
