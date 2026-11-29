"""
成员 B 真实视觉取证模块自动化测试（零外部依赖，直接构造真实图片字节验证 E1/E2/E3/E5）：
1. E1 图像鉴伪：验证低质缩略图降级 unverifiable + 高清正常图生成 ELA 热力图
2. E2 EXIF 校验：验证无 EXIF 微信压缩图降级 unverifiable + 写入早于报案时间 EXIF 检出 fraud_risk
3. E3 跨案检索：验证真实 dHash + 特征向量计算与同图命中
4. E5 车损检测：验证未放权重时优雅返回 tool_error 提示（不崩溃）
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.schemas import ImageCheckRequest
from app.services.vision.cross_case_search import (
    HISTORY_CASES_PATH,
    compute_dhash,
    compute_spatial_color_vector,
    run_cross_case_search,
)
from app.services.vision.damage_detector import run_damage_detection
from app.services.vision.exif_checker import run_exif_check
from app.services.vision.forgery_detector import run_forgery_check


def _make_textured_image(w: int = 640, h: int = 480, seed: int = 42) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 210, size=(h, w, 3), dtype=np.uint8)
    # 加几条几何边线，保证清晰度方差达标
    base[100:120, :, :] = 250
    base[:, 200:220, :] = 20
    return Image.fromarray(base, mode="RGB")


def _to_b64(img: Image.Image, exif_bytes: bytes | None = None, quality: int = 92) -> str:
    buf = io.BytesIO()
    if exif_bytes:
        img.save(buf, format="JPEG", quality=quality, exif=exif_bytes)
    else:
        img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def test_e1_forgery_quality_and_ela():
    # 1) 缩略图降级
    tiny = _make_textured_image(120, 100)
    res_tiny = run_forgery_check(ImageCheckRequest(claim_id="T1", image_base64=_to_b64(tiny)))
    assert res_tiny.status == "unverifiable"
    assert res_tiny.risk_direction == "neutral"

    # 2) 高清图真实运行 ELA 并输出热力图
    hd = _make_textured_image(640, 480)
    res_hd = run_forgery_check(ImageCheckRequest(claim_id="T1", photo_id="hd_01", image_base64=_to_b64(hd)))
    assert res_hd.status == "ok"
    assert res_hd.annotated_image_url and res_hd.annotated_image_url.endswith("_ela.jpg")


def test_e2_exif_missing_and_old_photo():
    img = _make_textured_image(640, 480)

    # 1) 缺失 EXIF（模拟微信转发）-> unverifiable，不误杀
    res_no_exif = run_exif_check(
        ImageCheckRequest(claim_id="T2", image_base64=_to_b64(img), reported_time="2026-11-29 10:00:00")
    )
    assert res_no_exif.status == "unverifiable"
    assert res_no_exif.risk_direction == "neutral"

    # 2) 写入 2025 年拍摄时间 + Adobe Photoshop -> fraud_risk
    exif = Image.Exif()
    exif[305] = "Adobe Photoshop 2025"  # Software
    exif[306] = "2025:09:12 16:18:05"   # DateTime
    res_old = run_exif_check(
        ImageCheckRequest(
            claim_id="T2",
            image_base64=_to_b64(img, exif_bytes=exif.tobytes()),
            reported_time="2026-11-29 10:00:00",
        )
    )
    assert res_old.status == "ok"
    assert res_old.verdict == "suspicious"
    assert res_old.risk_direction == "fraud_risk"


def test_e3_cross_case_real_match():
    img = _make_textured_image(640, 480, seed=99)
    h = compute_dhash(img)
    vec = compute_spatial_color_vector(img)

    # 临时备份 history_cases.json，插入该图作为历史案卷验证真实命中
    orig_text = HISTORY_CASES_PATH.read_text(encoding="utf-8")
    try:
        records = json.loads(orig_text)
        records.append(
            {
                "case_id": "CLM-20250101-999",
                "accident_date": "2025-01-01",
                "plate_number": "渝A00001",
                "dhash": h,
                "feature_vector": vec,
            }
        )
        HISTORY_CASES_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

        res = run_cross_case_search(
            ImageCheckRequest(
                claim_id="T3",
                image_base64=_to_b64(img),
                reported_time="2026-11-29 10:00:00",
                plate_number="渝A88X21",
            )
        )
        assert res.status == "ok"
        assert res.verdict == "suspicious"
        assert res.risk_direction == "fraud_risk"
        assert res.details["matched_case_id"] == "CLM-20250101-999"
    finally:
        HISTORY_CASES_PATH.write_text(orig_text, encoding="utf-8")


def test_e5_damage_graceful_when_no_weights():
    img = _make_textured_image(640, 480)
    res = run_damage_detection(ImageCheckRequest(claim_id="T5", image_base64=_to_b64(img)))
    # 尚未放置 best_car_damage.pt 或未装 ultralytics 时，应返回 tool_error 而非抛异常崩溃
    assert res.status in ("ok", "missing_input", "tool_error")


if __name__ == "__main__":
    test_e1_forgery_quality_and_ela()
    test_e2_exif_missing_and_old_photo()
    test_e3_cross_case_real_match()
    test_e5_damage_graceful_when_no_weights()
    print("ALL MEMBER-B REAL VISION TESTS PASSED!")
