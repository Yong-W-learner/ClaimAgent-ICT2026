"""下载固定版本的官方 ONNX 模型；服务运行时不自动访问外网。"""
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

URL = 'https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx'
SHA256 = 'c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5'


def main():
    destination = Path(os.environ.get('CLAIM_IMAGE_MODEL', str(Path(__file__).resolve().parents[1] / 'models' / 'mobilenetv2-12.onnx')))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == SHA256:
        print('Model already installed:', destination)
        return
    temporary = destination.with_suffix('.download')
    try:
        with urlopen(URL, timeout=120) as source, temporary.open('wb') as target:
            while block := source.read(1024 * 1024):
                target.write(block)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != SHA256:
            raise RuntimeError('模型校验失败，未替换已安装模型')
        temporary.replace(destination)
        print('Model installed:', destination)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
