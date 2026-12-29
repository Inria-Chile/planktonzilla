"""
(c) Inria

When a metadata table is thrown away, what is cached of a bad answer, what the pre-flight
asks for a reused imagefolder, and that the build holds one batch of records at a time.
No network.
"""

import io
import zipfile

import datasets
import pytest
from PIL import Image as PILImage

from planktonzilla.dataset_import import dataset_importer as di
from planktonzilla.dataset_import.metadata import MetadataContext, MetadataError, discard_if_unreadable
from planktonzilla.planktonzilla_dataset import generate_planktonzilla as gp
from planktonzilla.planktonzilla_dataset import make_planktonzilla as mk

TABLE = "https://publisher.example/table.csv"
ARCHIVE = "https://publisher.example/archive.zip"


class _Source(di.DatasetImporter):
    """One record per image of the imagefolder; ``fail`` makes the extraction raise."""

    metadata_urls = (TABLE,)
    fail = False
    needs_raw = False

    def extract_metadata(self, context):
        if self.fail:
            raise MetadataError("the service is down")
        for path in context.image_paths():
            yield self.metadata_key(path), {"Depth": 1.0}

    def metadata_needs_raw_download(self):
        return self.needs_raw

    def _download_and_extract(self):
        self.extracted_dirs = self.data_dir

    def _prepare_imagefolder(self):
        _image(self, "new")


def _image(source, name):
    path = source.imagefolder_dir / "copepoda" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", (8, 8)).save(path)


def _source(tmp_path, **settings):
    settings.setdefault("force_imagefolder_preparation", False)
    return _Source(
        data_dir=tmp_path,
        hf_dataset_name="x",
        push_to_hub=False,
        show_progress=False,
        raw_files_from="origin",
        download_uris=ARCHIVE,
        **settings,
    )


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(datasets.config, "HF_HUB_OFFLINE", True)


# --- the table follows the imagefolder -----------------------------------------------


def test_a_rebuilt_imagefolder_gets_a_new_table(tmp_path):
    source = _source(tmp_path)
    _image(source, "old")
    source.ensure_metadata()

    _source(tmp_path, force_imagefolder_preparation=True).import_dataset()

    assert source.metadata_for(["/copepoda/old.png", "/copepoda/new.png"]) == [{"Depth": 1.0}, {"Depth": 1.0}]


@pytest.mark.parametrize("flag", ["force_imagefolder_preparation", "force_download"])
def test_a_failed_reimport_leaves_no_table_to_reuse(tmp_path, monkeypatch, flag):
    source = _source(tmp_path)
    _image(source, "old")
    source.ensure_metadata()
    cached = source.metadata_cache_dir / "table.csv"
    cached.parent.mkdir(parents=True)
    cached.write_text("old answer")

    again = _source(tmp_path, **{flag: True})
    monkeypatch.setattr(again, "fail", True)
    with pytest.raises(MetadataError):
        again.import_dataset()

    assert not source.metadata_table_path.exists()
    assert cached.exists() is (flag != "force_download"), "only a re-download forgets what was downloaded"


# --- a bad answer is not kept --------------------------------------------------------


class _Answer:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def iter_content(self, chunk_size):
        yield self.body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _Session:
    def __init__(self, body):
        self.body = body

    def get(self, url, **kwargs):
        return _Answer(self.body)


def _zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.csv", "x\n")
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("name", "bad", "good"),
    [
        ("table.csv", b"\n<!DOCTYPE html><html>maintenance</html>", b"a,b\n1,2\n"),
        ("table.csv.zip", b"Service unavailable", _zip()),
    ],
)
def test_a_maintenance_answer_is_not_cached(tmp_path, name, bad, good):
    source = _source(tmp_path, max_download_retries=1)
    with pytest.raises(MetadataError):
        MetadataContext(source, session=_Session(bad)).download(TABLE, name)
    assert list(source.metadata_cache_dir.iterdir()) == []

    path = MetadataContext(source, session=_Session(good)).download(TABLE, name)

    assert path.read_bytes() == good


def test_a_cached_file_that_cannot_be_read_is_removed(tmp_path):
    cached = tmp_path / "table.csv"
    cached.write_text("not what was expected")

    with pytest.raises(MetadataError, match=r"table\.csv"), discard_if_unreadable(cached):
        raise KeyError("pid")

    assert not cached.exists()


# --- the pre-flight ------------------------------------------------------------------


def _publisher(monkeypatch, up):
    asked = []

    def probe(url, **kwargs):
        asked.append(url)
        return di.ProbeResult(kind="url", location=url, ok=up, detail="HTTP 200" if up else "HTTP 503")

    monkeypatch.setattr(di, "probe_url", probe)
    return asked


@pytest.mark.parametrize("flag", ["force_download", None])
def test_a_table_that_will_not_be_reused_does_not_excuse_a_dead_url(tmp_path, monkeypatch, flag):
    _publisher(monkeypatch, up=False)
    source = _source(tmp_path)
    _image(source, "old")
    source.ensure_metadata()

    results = _source(tmp_path, **({flag: True} if flag else {})).probe_downloads(timeout=5)
    (result,) = [result for result in results if result.kind == "metadata"]

    assert result.ok is (flag is None)


@pytest.mark.parametrize("scope", ["needed", "all"])
def test_a_reused_imagefolder_without_a_table_has_its_metadata_url_probed(tmp_path, monkeypatch, scope):
    asked = _publisher(monkeypatch, up=False)
    source = _source(tmp_path)
    _image(source, "old")

    checks, _ = mk.check_source_downloads([({"name": "x"}, source)], set(), scope=scope, timeout=5, audit=False)

    assert asked == ([TABLE] if scope == "needed" else [ARCHIVE, TABLE])
    check = next(check for check in checks if check.name == "download:x")
    assert not check.ok and check.blocking and TABLE in check.detail
    assert not any(check.name == "downloads-skipped" for check in checks)


def test_a_reused_imagefolder_whose_table_needs_the_archive_counts_as_a_fetch(tmp_path, monkeypatch):
    source = _source(tmp_path)
    _image(source, "old")
    cfg = type("Cfg", (), {"refresh": "reuse"})()

    checks, fetch_names = mk.report_source_state([({"name": "x"}, source)], cfg)
    assert fetch_names == [] and any(check.name == "metadata:x" for check in checks)

    monkeypatch.setattr(source, "needs_raw", True)
    _, fetch_names = mk.report_source_state([({"name": "x"}, source)], cfg)
    assert fetch_names == ["x"]

    source.ensure_metadata()
    checks, fetch_names = mk.report_source_state([({"name": "x"}, source)], cfg)
    assert fetch_names == [] and not any(check.name == "metadata:x" for check in checks)


# --- memory ----------------------------------------------------------------------------


def test_the_metadata_column_is_memory_mapped_and_read_batch_by_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "_METADATA_BATCH", 2)
    batches = []

    class Importer:
        def metadata_for(self, paths):
            batches.append(len(paths))
            return [{"ObjID": path} for path in paths]

    rows = datasets.Dataset.from_dict({"original_path": [f"/c/{i}.png" for i in range(5)]})
    out = gp.RedefineDataset.__new__(gp.RedefineDataset)._add_metadata(rows, Importer(), tmp_path)

    assert batches == [2, 2, 1]
    assert out["metadata"] == [f'{{"ObjID": "/c/{i}.png"}}' for i in range(5)]
    assert [str(tmp_path / "metadata.arrow")] == [entry["filename"] for entry in out.cache_files]
