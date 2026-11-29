r"""
成员 B 一键构建【历史案卷库 + 20 组多模态评测集】脚本

使用方法：
1. 从网上或开源数据集（Roboflow/Kaggle）找 6-10 张清晰车损照片（JPG/PNG，建议 >= 600x400），
   放进 d:\HuaWei\ICT2026\claim_agent\data\raw_car_images\
2. 运行：
   cd d:\HuaWei\ICT2026\claim_agent
   .\.venv\Scripts\python.exe -m scripts.build_eval_dataset
3. 脚本会自动完成：
   - 自动抽取前一半原图入库为【历史案卷底库】data/history_cases.json（用于 E3 跨案查重）
   - 自动生成 6 大类共 20 组带真实标签（Ground Truth）的评测样本存入 data/test_images/ 和 data/eval_dataset.json：
     ① normal_fresh（正常新拍高清原图 + 当天 EXIF）
     ② normal_wechat（正常无 EXIF 微信压缩图，测试防误杀能力）
     ③ reused_exact（历史旧图直接复用 + 2025 年 EXIF）
     ④ reused_cropped（历史旧图轻微裁剪/调亮复用，测试抗微改查重）
     ⑤ tampered_ps（局部高反差块拼接模拟篡改 + Photoshop EXIF）
     ⑥ low_quality_blur（极端模糊/低分辨率缩略图，测试缺件/补拍降级）
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from app.services.vision.cross_case_search import (
    HISTORY_CASES_PATH,
    compute_dhash,
    compute_spatial_color_vector,
)
from app.services.vision.image_io import PROJECT_ROOT

RAW_DIR = PROJECT_ROOT / "data" / "raw_car_images"
HISTORY_IMG_DIR = PROJECT_ROOT / "data" / "history_images"
TEST_IMG_DIR = PROJECT_ROOT / "data" / "test_images"
EVAL_JSON_PATH = PROJECT_ROOT / "data" / "eval_dataset.json"


def _make_exif(dt_str: str, software: str = "", make: str = "HUAWEI", model: str = "Mate 70 Pro") -> bytes:
    exif = Image.Exif()
    exif[271] = make
    exif[272] = model
    exif[306] = dt_str
    if software:
        exif[305] = software
    return exif.tobytes()


def _simulate_local_splice(img: Image.Image) -> Image.Image:
    """在图像局部区域制造不同压缩历史/高频纹理贴片，模拟局部 PS 篡改。"""
    canvas = img.convert("RGB").copy()
    w, h = canvas.size
    pw, ph = max(80, w // 4), max(80, h // 4)
    x0, y0 = w // 3, h // 3
    rng = np.random.default_rng(2026)
    # 构造带锐利边缘与局部高噪声的合成补丁
    patch = rng.integers(30, 230, size=(ph, pw, 3), dtype=np.uint8)
    patch[::4, :, :] = 240
    patch_img = Image.fromarray(patch, mode="RGB")
    canvas.paste(patch_img, (x0, y0))
    return canvas


def build_all() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_IMG_DIR.mkdir(parents=True, exist_ok=True)
    TEST_IMG_DIR.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    raw_files = sorted([p for p in RAW_DIR.iterdir() if p.suffix.lower() in exts])
    # 如果 raw_car_images 为空，也兼容直接读 history_images 里的原图
    if not raw_files:
        raw_files = sorted([p for p in HISTORY_IMG_DIR.iterdir() if p.suffix.lower() in exts])

    if len(raw_files) < 2:
        print(f"[提示] 请先在 {RAW_DIR} 放入至少 4-10 张清晰车损原图（JPG/PNG），再重新运行本脚本！")
        return

    # 1. 构建历史案卷底库（取前半部分原图作为历史已赔案件）
    split_idx = max(1, len(raw_files) // 2)
    history_sources = raw_files[:split_idx]
    fresh_sources = raw_files[split_idx:] or raw_files

    history_records: List[Dict] = []
    for i, fp in enumerate(history_sources, 1):
        img = Image.open(fp).convert("RGB")
        # 统一存一份到 history_images
        day = 11 + i  # 第1条固定为 2025-09-12，与回归演示用例对齐
        hist_out = HISTORY_IMG_DIR / f"CLM-202509{day:02d}-{i:03d}.jpg"
        img.save(hist_out, format="JPEG", quality=92, exif=_make_exif(f"2025:09:{day:02d} 14:20:00"))
        dhash = compute_dhash(img)
        vec = compute_spatial_color_vector(img)
        history_records.append(
            {
                "case_id": f"CLM-202509{day:02d}-{i:03d}",
                "accident_date": f"2025-09-{day:02d}",
                "plate_number": f"渝A8{i:02d}K9",
                "image_file": hist_out.name,
                "dhash": dhash,
                "phash": dhash,
                "feature_vector": vec,
                "image_summary": f"历史入库车损案卷（源自 {fp.name}）",
            }
        )

    HISTORY_CASES_PATH.write_text(json.dumps(history_records, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. 构造 6 大场景共 20 组标准评测样本
    eval_cases: List[Dict] = []
    case_seq = 1

    def add_case(scenario: str, expected_risk: str, expected_route: str, img_obj: Image.Image,
                 exif_bytes: bytes | None, quality: int, reported_time: str, desc: str) -> None:
        nonlocal case_seq
        cid = f"EVAL-{case_seq:03d}"
        out_path = TEST_IMG_DIR / f"{cid}_{scenario}.jpg"
        if exif_bytes:
            img_obj.convert("RGB").save(out_path, format="JPEG", quality=quality, exif=exif_bytes)
        else:
            img_obj.convert("RGB").save(out_path, format="JPEG", quality=quality)
        eval_cases.append(
            {
                "claim_id": cid,
                "scenario": scenario,
                "image_path": str(out_path),
                "reported_time": reported_time,
                "plate_number": f"渝B6{case_seq:02d}X1",
                "accident_desc": desc,
                "expected_risk": expected_risk,
                "expected_route": expected_route,
            }
        )
        case_seq += 1

    # ① 正常新拍原图（5组）
    for k in range(5):
        img = Image.open(fresh_sources[k % len(fresh_sources)]).convert("RGB")
        if k >= len(fresh_sources):
            img = ImageEnhance.Brightness(img).enhance(0.95 + 0.03 * (k % 3))
        add_case(
            "normal_fresh", "low", "standard_fast_track", img,
            _make_exif("2026:11:28 14:10:00"), 92, "2026-11-28 14:30:00",
            "地库转弯不慎剐蹭车身，现场即时拍摄原图。"
        )

    # ② 正常微信转发无 EXIF 图（3组，验证防误杀）
    for k in range(3):
        img = Image.open(fresh_sources[k % len(fresh_sources)]).convert("RGB")
        add_case(
            "normal_wechat", "low", "standard_fast_track", img,
            None, 82, "2026-11-28 15:00:00",
            "车主通过微信转发的事故照片（无 EXIF），属于正常小额剐蹭。"
        )

    # ③ 历史旧图原样跨案复用（4组）
    for k in range(4):
        src_fp = history_sources[k % len(history_sources)]
        img = Image.open(src_fp).convert("RGB")
        add_case(
            "reused_exact", "high", "fraud_investigation", img,
            _make_exif("2025:09:12 16:18:05"), 90, "2026-11-28 16:00:00",
            "疑似直接复用历史理赔旧图重复报案。"
        )

    # ④ 历史旧图轻微裁剪/调亮复用（3组）
    for k in range(3):
        src_fp = history_sources[k % len(history_sources)]
        img = Image.open(src_fp).convert("RGB")
        w, h = img.size
        cropped = img.crop((int(w * 0.03), int(h * 0.03), int(w * 0.97), int(h * 0.97))).resize((w, h))
        cropped = ImageEnhance.Brightness(cropped).enhance(1.06)
        add_case(
            "reused_cropped", "high", "fraud_investigation", cropped,
            None, 88, "2026-11-28 16:20:00",
            "疑似对历史旧图做轻微裁剪与调亮后去除 EXIF 重复索赔。"
        )

    # ⑤ 模拟局部篡改 + Photoshop 痕迹（3组）
    for k in range(3):
        img = Image.open(fresh_sources[k % len(fresh_sources)]).convert("RGB")
        tampered = _simulate_local_splice(img)
        add_case(
            "tampered_ps", "high", "fraud_investigation", tampered,
            _make_exif("2026:11:28 14:20:00", software="Adobe Photoshop 2025"), 95, "2026-11-28 14:30:00",
            "疑似使用图像编辑软件局部拼接夸大损伤。"
        )

    # ⑥ 低分辨率模糊图（2组，测试质量预检降级与补拍引导）
    for k in range(2):
        img = Image.open(fresh_sources[k % len(fresh_sources)]).convert("RGB")
        blur_tiny = img.resize((220, 160)).filter(ImageFilter.GaussianBlur(radius=3))
        add_case(
            "low_quality_blur", "unverifiable", "request_supplement", blur_tiny,
            None, 60, "2026-11-28 17:00:00",
            "上传照片严重模糊且分辨率过低，需提示补拍原图。"
        )

    EVAL_JSON_PATH.write_text(json.dumps(eval_cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[成功] 已生成历史案卷底库：{len(history_records)} 案 -> {HISTORY_CASES_PATH}")
    print(f"[成功] 已生成标准评测数据集：{len(eval_cases)} 组 -> {EVAL_JSON_PATH}")
    print(f"[目录] 评测图片已输出至：{TEST_IMG_DIR}")


if __name__ == "__main__":
    build_all()
