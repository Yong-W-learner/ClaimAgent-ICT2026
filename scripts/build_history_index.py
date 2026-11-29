"""
成员 B 历史案卷图库一键入库脚本：
将你收集的 15-20 张历史车损照片放到 claim_agent/data/history_images/ 目录下，
文件名建议格式：CLM-20250912-004_2025-09-12_渝A88X21.jpg（也可以直接任意命名），
运行：
    cd d:\HuaWei\ICT2026\claim_agent
    python -m scripts.build_history_index
自动计算全部 dHash 指纹 + 96 维空间特征向量并写入 data/history_cases.json！
"""

from __future__ import annotations

import json
from pathlib import Path

from app.services.vision.cross_case_search import (
    HISTORY_CASES_PATH,
    compute_dhash,
    compute_spatial_color_vector,
)
from app.services.vision.image_io import PROJECT_ROOT, open_pil_image

IMAGES_DIR = PROJECT_ROOT / "data" / "history_images"


def build_index() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted([p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in exts])

    if not files:
        print(f"[提示] {IMAGES_DIR} 目录暂无图片。请先放入历史车损照片后再运行本脚本。")
        return

    records = []
    for idx, fp in enumerate(files, 1):
        raw = fp.read_bytes()
        img = open_pil_image(raw)
        dhash = compute_dhash(img)
        vec = compute_spatial_color_vector(img)

        parts = fp.stem.split("_")
        case_id = parts[0] if len(parts) >= 1 and parts[0].startswith("CLM") else f"CLM-2025{idx:04d}"
        accident_date = parts[1] if len(parts) >= 2 else "2025-09-12"
        plate = parts[2] if len(parts) >= 3 else f"渝A{idx:03d}X9"

        records.append(
            {
                "case_id": case_id,
                "accident_date": accident_date,
                "plate_number": plate,
                "image_file": fp.name,
                "dhash": dhash,
                "phash": dhash,
                "feature_vector": vec,
                "image_summary": f"历史入库案卷图片 {fp.name}",
            }
        )

    with HISTORY_CASES_PATH.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"[成功] 已为 {len(records)} 张历史照片生成指纹与特征向量 -> {HISTORY_CASES_PATH}")


if __name__ == "__main__":
    build_index()
