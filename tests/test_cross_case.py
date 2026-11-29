"""使用真实模型与临时 SQLite 索引，不写入正式历史库。"""
import base64
from contextlib import closing
import io
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.schemas import CrossCaseRequest, HistoryImageRequest
from app.services.cross_case import ImageIndex
from app.services.evidence_service import check_cross_case_retrieval


@pytest.fixture
def index(monkeypatch):
    with tempfile.TemporaryDirectory(prefix='claim-retrieval-') as directory:
        path = Path(directory) / 'images.sqlite3'
        monkeypatch.setenv('CLAIM_IMAGE_DB', str(path))
        yield ImageIndex(path)


@pytest.fixture
def raw():
    # 有纹理、有形状的测试图，避免纯色 pHash 碰撞。
    pixels = np.random.default_rng(100).integers(0, 180, (240, 320, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 80, 260, 190), fill=(20, 80, 180))
    draw.ellipse((60, 160, 110, 210), fill='black')
    draw.line((150, 100, 220, 170), fill='white', width=6)
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=95)
    return buffer.getvalue()


def add(index, raw, image_id='old-photo', case='OLD', incident=None):
    req = HistoryImageRequest(image_id=image_id, case_id=case, incident_id=incident,
                              accident_date='2024-08-07', image_base64=base64.b64encode(raw).decode())
    return index.add(req, raw)


def query(raw, **changes):
    return CrossCaseRequest(claim_id='NEW', image_base64=base64.b64encode(raw).decode(), **changes)


def test_real_embedding_and_persistence(index, raw):
    info = add(index, raw)
    assert info['vector_dimension'] == 1280
    result = ImageIndex(index.db_path).search(query(raw), raw)
    assert result['matches'][0]['match_type'] == 'cross_case_exact'
    assert result['matches'][0]['vector_similarity'] == pytest.approx(1, abs=1e-5)


def test_compressed_resized_and_vector_recall(index, raw):
    add(index, raw)
    with Image.open(io.BytesIO(raw)) as image:
        out = io.BytesIO()
        image.resize((640, 480)).save(out, format='JPEG', quality=75)
    changed = out.getvalue()
    result = index.search(query(changed), changed)
    hit = result['matches'][0]
    assert not hit['sha256_equal']
    assert hit['phash_distance'] <= 6
    assert hit['vector_similarity'] > .85


def test_same_case_and_related_incident_are_not_fraud(index, raw):
    add(index, raw, incident='INCIDENT-1')
    req = query(raw)
    req.claim_id = 'OLD'
    result = check_cross_case_retrieval(req)
    assert result.risk_direction == 'neutral'
    assert result.details['matches'][0]['match_type'] == 'same_case_duplicate'
    result = check_cross_case_retrieval(query(raw, incident_id='INCIDENT-1'))
    assert result.risk_direction == 'neutral'
    assert result.details['matches'][0]['match_type'] == 'related_incident'


def test_exact_match_returns_evidence(index, raw):
    add(index, raw)
    result = check_cross_case_retrieval(query(raw))
    assert result.verdict == 'suspicious'
    assert result.details['matched_case_id'] == 'OLD'
    assert result.details['matched_date'] == '2024-08-07'


def test_vector_only_is_candidate_not_proof(index, raw):
    add(index, raw)
    # 修改库中哈希仅用于隔离检验向量召回分支。
    with closing(sqlite3.connect(index.db_path)) as conn:
        conn.execute("UPDATE images SET sha256='different', phash='ffffffffffffffff'")
        conn.commit()
    result = check_cross_case_retrieval(query(raw))
    assert result.details['matches'][0]['match_type'] == 'visual_candidate'
    assert result.risk_direction == 'neutral'


def test_empty_index_and_invalid_image(index, raw):
    assert check_cross_case_retrieval(query(raw)).status == 'unverifiable'
    assert check_cross_case_retrieval(query(b'not an image')).status == 'tool_error'
    assert check_cross_case_retrieval(CrossCaseRequest(claim_id='NEW')).status == 'missing_input'


def test_unrelated_image_no_forced_hit(index, raw):
    add(index, raw)
    buf = io.BytesIO()
    Image.new('RGB', (320, 240), 'red').save(buf, format='PNG')
    result = index.search(query(buf.getvalue()), buf.getvalue())
    assert not any(m['match_type'] == 'cross_case_exact' for m in result['matches'])
    assert not any(m['match_type'] == 'cross_case_near_duplicate' for m in result['matches'])


def test_duplicate_id_and_model_version_mismatch(index, raw):
    add(index, raw)
    with pytest.raises(ValueError, match='image_id'):
        add(index, raw)
    with closing(sqlite3.connect(index.db_path)) as conn:
        conn.execute("UPDATE images SET model_version='obsolete'")
        conn.commit()
    assert check_cross_case_retrieval(query(raw)).status == 'tool_error'


def test_missing_model_is_not_normal(index, raw, monkeypatch):
    monkeypatch.setenv('CLAIM_IMAGE_MODEL', str(index.db_path.parent / 'missing.onnx'))
    assert check_cross_case_retrieval(query(raw)).status == 'tool_error'
