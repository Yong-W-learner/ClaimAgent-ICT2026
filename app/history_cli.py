"""历史图片入库和检索 CLI：python -m app.history_cli --help。"""
import argparse
import base64
import json
import io
import tempfile
from pathlib import Path

from app.schemas import CrossCaseRequest, HistoryImageRequest
from app.services.cross_case import ImageIndex
from app.services.evidence_service import check_cross_case_retrieval


def main():
    parser = argparse.ArgumentParser(description='真实历史图片入库与检索')
    sub = parser.add_subparsers(dest='action', required=True)
    add = sub.add_parser('add')
    add.add_argument('--image', required=True)
    add.add_argument('--image-id', required=True)
    add.add_argument('--case-id', required=True)
    add.add_argument('--date', required=True, help='历史事故日期 YYYY-MM-DD')
    add.add_argument('--incident-id')
    add.add_argument('--plate')
    search = sub.add_parser('search')
    search.add_argument('--image', required=True)
    search.add_argument('--case-id', required=True, help='当前案件编号')
    search.add_argument('--incident-id')
    demo = sub.add_parser('demo', help='使用自动清理的临时库验证，不写入正式历史库')
    demo.add_argument('--image', required=True)
    batch = sub.add_parser('import', help='按CSV清单批量入库，失败时整批回滚')
    batch.add_argument('--manifest', required=True)
    batch.add_argument('--check', action='store_true', help='只检查清单，不写入数据库')
    sub.add_parser('list', help='查看历史库中的图片和案件数量')
    args = parser.parse_args()
    if args.action in ('import', 'list'):
        from app.history_import import import_manifest
        try:
            result = (ImageIndex().inventory() if args.action == 'list' else
                      import_manifest(args.manifest, check_only=args.check))
        except (ValueError, RuntimeError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    raw = Path(args.image).read_bytes()
    encoded = base64.b64encode(raw).decode('ascii')
    if args.action == 'demo':
        from PIL import Image
        with tempfile.TemporaryDirectory(prefix='claim-demo-') as directory:
            index = ImageIndex(Path(directory) / 'demo.sqlite3')
            history = HistoryImageRequest(image_id='DEMO-PHOTO', case_id='DEMO-OLD',
                                           accident_date='2024-08-07', image_base64=encoded)
            index.add(history, raw)
            with Image.open(io.BytesIO(raw)) as image:
                output = io.BytesIO()
                image.convert('RGB').resize((640, 480)).save(output, format='JPEG', quality=75)
            results = {}
            for name, content, case in [('original', raw, 'DEMO-NEW'),
                                        ('compressed_resized', output.getvalue(), 'DEMO-NEW'),
                                        ('same_case', raw, 'DEMO-OLD')]:
                result = index.search(CrossCaseRequest(claim_id=case), content)
                results[name] = result['matches']
            print(json.dumps({'demo_only': True, 'results': results,
                              'note': '历史日期及案件编号为演示构造；临时库退出后自动删除。'}, ensure_ascii=False, indent=2))
        return
    if args.action == 'add':
        req = HistoryImageRequest(image_id=args.image_id, case_id=args.case_id,
                                  accident_date=args.date, incident_id=args.incident_id,
                                  plate_number=args.plate, image_base64=encoded)
        result = ImageIndex().add(req, raw)
    else:
        req = CrossCaseRequest(claim_id=args.case_id, incident_id=args.incident_id, image_base64=encoded)
        result = check_cross_case_retrieval(req).model_dump()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
