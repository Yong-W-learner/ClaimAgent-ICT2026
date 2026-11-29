"""CSV 历史图片清单校验与原子批量入库。"""
import base64
import csv
from pathlib import Path

from PIL import Image

from app.schemas import HistoryImageRequest
from app.services.cross_case import ImageIndex

REQUIRED = {'image_id', 'case_id', 'accident_date', 'image_path'}


def read_manifest(manifest):
    path = Path(manifest).resolve()
    entries = []
    ids = set()
    with path.open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError('CSV 缺少必填列：' + ', '.join(sorted(REQUIRED)))
        for line, row in enumerate(reader, 2):
            try:
                fields = {key: (value or '').strip() for key, value in row.items() if key is not None}
                if not fields['image_path']:
                    raise ValueError('image_path 不能为空')
                image = Path(fields['image_path'])
                image = image.resolve() if image.is_absolute() else (path.parent / image).resolve()
                if not image.is_file():
                    raise ValueError(f'图片不存在：{image}')
                if not 0 < image.stat().st_size <= 10 * 1024 * 1024:
                    raise ValueError('图片为空或超过10 MiB')
                with Image.open(image) as opened:
                    opened.verify()
                # 模式校验不依赖模型，也不写入数据库。
                req = HistoryImageRequest(
                    image_id=fields['image_id'], case_id=fields['case_id'],
                    accident_date=fields['accident_date'],
                    incident_id=fields.get('incident_id') or None,
                    plate_number=fields.get('plate_number') or None,
                    image_base64='manifest-validation',
                )
                if req.image_id in ids:
                    raise ValueError(f'CSV 内图片编号重复：{req.image_id}')
                ids.add(req.image_id)
                entries.append((req, image))
            except (ValueError, OSError, SyntaxError) as exc:
                raise ValueError(f'CSV 第 {line} 行错误：{exc}') from exc
    if not entries:
        raise ValueError('CSV 只有表头，没有历史图片；请填写真实资料后再导入')
    return entries


def import_manifest(manifest, index=None, check_only=False):
    entries = read_manifest(manifest)
    store = index or ImageIndex()
    existing = {row['image_id'] for row in store.inventory()['images']}
    duplicates = sorted(req.image_id for req, _ in entries if req.image_id in existing)
    if duplicates:
        raise ValueError('历史库已有这些图片编号，未导入：' + ', '.join(duplicates))
    if check_only:
        return {'check_only': True, 'valid_images': len(entries),
                'case_count': len({req.case_id for req, _ in entries}), 'database_changed': False}

    def payloads():
        for req, image in entries:
            raw = image.read_bytes()
            req.image_base64 = base64.b64encode(raw).decode('ascii')
            yield req, raw

    return store.add_batch(payloads())
