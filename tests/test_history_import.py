import csv
import tempfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from app.history_import import import_manifest
from app.schemas import CrossCaseRequest
from app.services.cross_case import ImageIndex


@pytest.fixture
def batch():
    with tempfile.TemporaryDirectory(prefix='claim-batch-') as directory:
        root = Path(directory)
        image = Image.new('RGB', (160, 120), 'gray')
        ImageDraw.Draw(image).rectangle((20, 30, 140, 90), fill='navy')
        image.save(root / 'photo.jpg')
        manifest = root / 'manifest.csv'
        with manifest.open('w', encoding='utf-8-sig', newline='') as target:
            writer = csv.writer(target)
            writer.writerow(['image_id', 'case_id', 'accident_date', 'image_path', 'incident_id', 'plate_number'])
            writer.writerow(['IMG-1', 'OLD-1', '2024-08-07', 'photo.jpg', '', ''])
            writer.writerow(['IMG-2', 'OLD-2', '2024-08-08', 'photo.jpg', '', ''])
        yield root, manifest, ImageIndex(root / 'index.sqlite3')


def test_check_only_does_not_create_database(batch):
    _, manifest, store = batch
    result = import_manifest(manifest, store, check_only=True)
    assert result['valid_images'] == 2
    assert not store.db_path.exists()


def test_batch_persists_and_searches_after_reopen(batch):
    root, manifest, store = batch
    assert import_manifest(manifest, store)['imported_count'] == 2
    reopened = ImageIndex(store.db_path)
    assert reopened.inventory()['case_count'] == 2
    result = reopened.search(CrossCaseRequest(claim_id='NEW'), (root / 'photo.jpg').read_bytes())
    assert {m['case_id'] for m in result['matches']} == {'OLD-1', 'OLD-2'}


def test_duplicate_import_does_not_overwrite(batch):
    _, manifest, store = batch
    import_manifest(manifest, store)
    with pytest.raises(ValueError, match='已有'):
        import_manifest(manifest, store)
    assert store.inventory()['image_count'] == 2


def test_bad_row_does_not_import_first_row(batch):
    _, manifest, store = batch
    text = manifest.read_text(encoding='utf-8-sig').replace('IMG-2,OLD-2,2024-08-08,photo.jpg', 'IMG-2,OLD-2,2024-08-08,missing.jpg')
    manifest.write_text(text, encoding='utf-8')
    with pytest.raises(ValueError, match='第 3 行'):
        import_manifest(manifest, store)
    assert not store.db_path.exists()


def test_model_failure_rolls_back_entire_batch(batch, monkeypatch):
    _, manifest, store = batch
    original = store.features
    calls = 0

    def features(raw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('模拟第二张图片模型失败')
        return original(raw)

    monkeypatch.setattr(store, 'features', features)
    with pytest.raises(RuntimeError):
        import_manifest(manifest, store)
    assert store.inventory()['image_count'] == 0


def test_empty_manifest_is_not_success(batch):
    _, manifest, store = batch
    manifest.write_text('image_id,case_id,accident_date,image_path\n', encoding='utf-8')
    with pytest.raises(ValueError, match='只有表头'):
        import_manifest(manifest, store)
