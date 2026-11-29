"""真实 HTTP 回归：使用独立端口和自动清理的临时历史库。"""
import base64
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw


def test_history_upload_and_search_over_http():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='claim-http-') as directory:
        env = dict(os.environ, CLAIM_IMAGE_DB=str(Path(directory) / 'history.sqlite3'))
        process = subprocess.Popen(
            [sys.executable, '-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', str(port)],
            cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
        )
        base = f'http://127.0.0.1:{port}'

        def call(path, body=None):
            req = Request(base + path, data=None if body is None else json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'})
            with urlopen(req, timeout=15) as response:
                return response.status, json.loads(response.read())

        try:
            deadline = time.monotonic() + 15
            while True:
                try:
                    call('/health')
                    break
                except URLError:
                    assert process.poll() is None, '测试服务器启动失败'
                    assert time.monotonic() < deadline, '测试服务器启动超时'
                    time.sleep(.1)
            image = Image.new('RGB', (320, 240), 'gray')
            draw = ImageDraw.Draw(image)
            draw.rectangle((20, 60, 250, 180), fill='navy')
            draw.line((80, 90, 230, 150), fill='white', width=5)
            buffer = io.BytesIO()
            image.save(buffer, format='JPEG')
            encoded = base64.b64encode(buffer.getvalue()).decode()
            status, added = call('/api/v1/evidence/history-image', {
                'image_id': 'http-photo', 'case_id': 'OLD-HTTP',
                'accident_date': '2024-08-07', 'image_base64': encoded,
            })
            assert status == 200 and added['vector_dimension'] == 1280
            status, result = call('/api/v1/evidence/cross-case', {
                'claim_id': 'NEW-HTTP', 'image_base64': encoded,
            })
            assert status == 200 and result['verdict'] == 'suspicious'
            assert result['details']['matches'][0]['match_type'] == 'cross_case_exact'
            _, result = call('/api/v1/evidence/cross-case', {
                'claim_id': 'OLD-HTTP', 'image_base64': encoded,
            })
            assert result['risk_direction'] == 'neutral'
            try:
                call('/api/v1/evidence/history-image', {
                    'image_id': 'http-photo', 'case_id': 'OLD-HTTP',
                    'accident_date': '2024-08-07', 'image_base64': encoded,
                })
                raise AssertionError('重复图片编号应返回400')
            except HTTPError as exc:
                assert exc.code == 400
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
