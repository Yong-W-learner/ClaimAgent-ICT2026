"""持久化图片索引：SHA256、pHash 和 MobileNetV2 池化特征余弦召回。"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
from functools import lru_cache
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=2)
def _encoder(model_path: str):
    import onnx
    import onnxruntime as ort

    path = Path(model_path)
    if not path.is_file():
        raise RuntimeError('图片向量模型未安装，请运行 python -m app.setup_retrieval')
    model = onnx.load(str(path))
    pools = [n for n in model.graph.node if n.op_type == 'GlobalAveragePool']
    if not pools:
        raise RuntimeError('模型缺少 GlobalAveragePool 特征层，请使用指定模型')
    output = pools[-1].output[0]
    del model.graph.output[:]
    model.graph.output.append(onnx.helper.make_tensor_value_info(output, onnx.TensorProto.FLOAT, [1, 1280, 1, 1]))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=['CPUExecutionProvider'])
    version = 'mobilenetv2-pool-v1:' + hashlib.sha256(path.read_bytes()).hexdigest()
    return session, version


class ImageIndex:
    def __init__(self, db_path=None, model_path=None):
        self.db_path = Path(db_path or os.environ.get('CLAIM_IMAGE_DB', str(ROOT / 'data' / 'image_index.sqlite3')))
        self.model_path = str(Path(model_path or os.environ.get('CLAIM_IMAGE_MODEL', str(ROOT / 'models' / 'mobilenetv2-12.onnx'))).resolve())

    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute('''CREATE TABLE IF NOT EXISTS images (
            image_id TEXT PRIMARY KEY, case_id TEXT NOT NULL, incident_id TEXT,
            accident_date TEXT NOT NULL, plate_number TEXT, sha256 TEXT NOT NULL,
            phash TEXT NOT NULL, embedding TEXT NOT NULL, model_version TEXT NOT NULL,
            image_bytes BLOB NOT NULL)''')
        conn.execute('CREATE INDEX IF NOT EXISTS ix_images_sha ON images(sha256)')
        return conn

    def features(self, raw):
        if not raw or len(raw) > 10 * 1024 * 1024:
            raise ValueError('图片为空或超过 10 MiB')
        try:
            with Image.open(io.BytesIO(raw)) as original:
                image = ImageOps.exif_transpose(original).convert('RGB')
                image.load()
        except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError('图片无法解析或尺寸过大') from exc
        phash = str(imagehash.phash(image))
        session, version = _encoder(self.model_path)
        # 保持长宽比，短边缩放到256后中心裁剪224，与模型文档一致。
        w, h = image.size
        resized = image.resize((round(w * 256 / min(w, h)), round(h * 256 / min(w, h))), Image.Resampling.BILINEAR)
        x, y = (resized.width - 224) // 2, (resized.height - 224) // 2
        pixels = np.asarray(resized.crop((x, y, x + 224, y + 224)), dtype=np.float32) / 255
        pixels = (pixels - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
        tensor = pixels.transpose(2, 0, 1)[None].astype(np.float32)
        vector = session.run(None, {session.get_inputs()[0].name: tensor})[0].reshape(-1)
        norm = float(np.linalg.norm(vector))
        if vector.size != 1280 or not np.isfinite(vector).all() or norm < 1e-12:
            raise RuntimeError('模型返回无效的图片向量')
        return hashlib.sha256(raw).hexdigest(), phash, vector / norm, version

    def add(self, req, raw):
        sha, phash, vector, version = self.features(raw)
        conn = self._connect()
        try:
            with conn:
                conn.execute('INSERT INTO images VALUES (?,?,?,?,?,?,?,?,?,?)', (
                    req.image_id, req.case_id, req.incident_id, req.accident_date.isoformat(),
                    req.plate_number, sha, phash, json.dumps(vector.tolist()), version, raw))
        except sqlite3.IntegrityError as exc:
            raise ValueError('image_id 已存在，请使用新的图片编号') from exc
        finally:
            conn.close()
        return {'image_id': req.image_id, 'case_id': req.case_id, 'sha256': sha,
                'phash': phash, 'vector_dimension': int(vector.size), 'model_version': version}

    def search(self, req, raw):
        sha, phash, vector, version = self.features(raw)
        conn = self._connect()
        try:
            rows = conn.execute('SELECT image_id,case_id,incident_id,accident_date,plate_number,sha256,phash,embedding,model_version FROM images').fetchall()
        finally:
            conn.close()
        matches = []
        for row in rows:
            if row['model_version'] != version:
                raise RuntimeError('历史库的向量模型版本不一致，请用原始图片重建索引')
            other = np.asarray(json.loads(row['embedding']), dtype=np.float32)
            if other.shape != vector.shape or not np.isfinite(other).all():
                raise RuntimeError('历史向量损坏，需要重建索引')
            similarity = float(np.clip(np.dot(vector, other), -1, 1))
            distance = imagehash.hex_to_hash(phash) - imagehash.hex_to_hash(row['phash'])
            exact = sha == row['sha256']
            near = distance <= req.phash_threshold
            if not (exact or near or similarity >= req.vector_threshold):
                continue
            same_case = row['case_id'] == req.claim_id
            related = bool(req.incident_id and row['incident_id'] == req.incident_id)
            category = ('same_case_duplicate' if same_case else 'related_incident' if related else
                        'cross_case_exact' if exact else 'cross_case_near_duplicate' if near else 'visual_candidate')
            matches.append({
                'image_id': row['image_id'], 'case_id': row['case_id'],
                'accident_date': row['accident_date'], 'plate_number': row['plate_number'],
                'match_type': category, 'sha256_equal': exact,
                'phash_distance': int(distance), 'vector_similarity': round(similarity, 6),
                'plate_match': None if not req.plate_number or not row['plate_number'] else req.plate_number == row['plate_number'],
                'needs_manual_verification': not same_case,
                'reason': '文件完全一致' if exact else '感知指纹接近，需核对细节' if near else '仅视觉特征相似，不能据此认定同图',
            })
        priority = {'cross_case_exact': 0, 'cross_case_near_duplicate': 1, 'visual_candidate': 2,
                    'related_incident': 3, 'same_case_duplicate': 4}
        matches.sort(key=lambda m: (priority[m['match_type']], -m['vector_similarity'], m['phash_distance'], m['image_id']))
        return {'matches': matches[:req.retrieval_top_k], 'searched_images': len(rows),
                'candidate_count': len(matches), 'model_version': version,
                'vector_dimension': 1280, 'vector_threshold': req.vector_threshold,
                'phash_threshold': req.phash_threshold,
                'note': '阈值为演示配置，需真实样本校准；向量相似度不是欺诈概率。'}

    def add_batch(self, entries):
        """同一批次全部成功才提交，任意一张失败则回滚，不覆盖旧记录。"""
        conn = self._connect()
        added = []
        try:
            with conn:
                for req, raw in entries:
                    sha, phash, vector, version = self.features(raw)
                    try:
                        conn.execute('INSERT INTO images VALUES (?,?,?,?,?,?,?,?,?,?)', (
                            req.image_id, req.case_id, req.incident_id, req.accident_date.isoformat(),
                            req.plate_number, sha, phash, json.dumps(vector.tolist()), version, raw))
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(f'图片编号 {req.image_id} 已存在，本批次未提交') from exc
                    added.append({'image_id': req.image_id, 'case_id': req.case_id})
        finally:
            conn.close()
        return {'imported_count': len(added), 'images': added}

    def inventory(self):
        """不返回图片或向量，便于核对正式入库情况。"""
        if not self.db_path.exists():
            return {'image_count': 0, 'case_count': 0, 'images': []}
        conn = self._connect()
        try:
            rows = conn.execute('SELECT image_id,case_id,incident_id,accident_date,plate_number,model_version FROM images ORDER BY case_id,image_id').fetchall()
        finally:
            conn.close()
        images = [dict(row) for row in rows]
        return {'image_count': len(images), 'case_count': len({r['case_id'] for r in images}), 'images': images}
