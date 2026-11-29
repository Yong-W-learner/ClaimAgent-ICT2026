from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STATIC_ANNOTATED_DIR = PROJECT_ROOT / "static" / "annotated"
STATIC_ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)


def load_image_bytes(
    image_path: Optional[str] = None,
    image_base64: Optional[str] = None,
) -> Optional[bytes]:
    """统一加载图像原始字节（支持本地路径与 Base64）。"""
    if image_path:
        p = Path(image_path)
        if p.exists() and p.is_file():
            return p.read_bytes()
    if image_base64:
        payload = image_base64.split(",", 1)[-1].strip()
        try:
            return base64.b64decode(payload)
        except Exception:
            return None
    return None


def open_pil_image(raw_bytes: bytes):
    """将原始字节转为 PIL Image（RGB）并返回原图对象。"""
    from PIL import Image

    img = Image.open(io.BytesIO(raw_bytes))
    img.load()
    return img


def assess_image_quality(raw_bytes: bytes) -> Tuple[bool, str, dict]:
    """
    图像质量预检（防低质图/极端模糊图误杀）：
    返回 (is_acceptable, reason, metrics)
    """
    try:
        import numpy as np
        from PIL import ImageFilter

        img = open_pil_image(raw_bytes)
        w, h = img.size
        file_kb = round(len(raw_bytes) / 1024.0, 2)

        # 用边缘滤镜近似拉普拉斯清晰度，无需强依赖 OpenCV
        gray = img.convert("L").resize((min(w, 512), min(h, 512)))
        edges = gray.filter(ImageFilter.FIND_EDGES)
        sharpness = float(np.var(np.asarray(edges, dtype=np.float32)))

        metrics = {
            "width": w,
            "height": h,
            "file_kb": file_kb,
            "sharpness_var": round(sharpness, 2),
        }

        if w < 300 or h < 300:
            return False, f"图片分辨率过低（{w}x{h}），疑似缩略图或严重压缩", metrics
        if file_kb < 15.0:
            return False, f"图片文件体积过小（{file_kb}KB），压缩失真严重", metrics
        if sharpness < 45.0:
            return False, f"画面模糊度过高（清晰度方差 {sharpness:.1f}），难以可靠核验细节", metrics

        return True, "ok", metrics
    except Exception as e:
        return False, f"图像解析失败：{e}", {}


def save_annotated_image(pil_img, filename: str) -> str:
    """保存标注图或热力图到 static/annotated 并返回相对访问 URL。"""
    STATIC_ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    out_path = STATIC_ANNOTATED_DIR / safe_name
    pil_img.convert("RGB").save(out_path, format="JPEG", quality=92)
    return f"/static/annotated/{safe_name}"
