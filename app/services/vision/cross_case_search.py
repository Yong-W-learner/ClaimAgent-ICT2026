from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.schemas import EvidenceNode, ImageCheckRequest
from app.services.vision.image_io import PROJECT_ROOT, load_image_bytes, open_pil_image

HISTORY_CASES_PATH = PROJECT_ROOT / "data" / "history_cases.json"


def compute_dhash(pil_img, hash_size: int = 8) -> str:
    """纯 PIL 计算 64-bit 差异哈希（dHash），抗轻微缩放与亮度变化。"""
    gray = pil_img.convert("L").resize((hash_size + 1, hash_size))
    pixels = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
    bits = []
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits.append("1" if pixels[offset + col] > pixels[offset + col + 1] else "0")
    return f"{int(''.join(bits), 2):016x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    try:
        x = int(h1, 16) ^ int(h2, 16)
        return bin(x).count("1")
    except Exception:
        return 64


def compute_spatial_color_vector(pil_img, grid: int = 4) -> List[float]:
    """
    计算 4x4 空间网格 RGB+亮度 归一化特征向量（96 维），无需重依赖即可秒级做跨案相似图检索。
    成员 B 后续若配置了 CLIP/DINOv2，可直接替换此函数。
    """
    import numpy as np

    rgb = pil_img.convert("RGB").resize((128, 128))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    step = 128 // grid
    feats: List[float] = []
    for r in range(grid):
        for c in range(grid):
            patch = arr[r * step : (r + 1) * step, c * step : (c + 1) * step, :]
            means = patch.mean(axis=(0, 1))
            stds = patch.std(axis=(0, 1))
            feats.extend([float(x) for x in means])
            feats.extend([float(x) for x in stds])
    norm = math.sqrt(sum(v * v for v in feats)) + 1e-8
    return [round(v / norm, 5) for v in feats]


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1)) + 1e-8
    n2 = math.sqrt(sum(b * b for b in v2)) + 1e-8
    return round(dot / (n1 * n2), 4)


def _load_history() -> List[Dict]:
    if not HISTORY_CASES_PATH.exists():
        return []
    with HISTORY_CASES_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_cross_case_search(req: ImageCheckRequest) -> EvidenceNode:
    raw = load_image_bytes(req.image_path, req.image_base64)
    if raw is None:
        return EvidenceNode(
            node_id="E3_cross_case",
            evidence_type="cross_case_retrieval",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.30,
            summary="未接收到可读图片文件，无法执行跨案图库检索。",
            details={"photo_id": req.photo_id, "reason": "image_not_provided"},
            status="missing_input",
        )

    history = _load_history()
    if not history:
        return EvidenceNode(
            node_id="E3_cross_case",
            evidence_type="cross_case_retrieval",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.35,
            summary="历史案卷底库为空，暂无法完成跨案查重。",
            details={"photo_id": req.photo_id, "searched_cases": 0},
            status="unverifiable",
        )

    img = open_pil_image(raw)
    query_hash = compute_dhash(img)
    query_vec = compute_spatial_color_vector(img)

    best_hit: Optional[Dict] = None
    best_dist = 64
    best_sim = 0.0

    for item in history:
        h = item.get("dhash") or item.get("phash") or ""
        dist = hamming_distance_hex(query_hash, h) if h else 64
        vec = item.get("feature_vector") or []
        sim = cosine_similarity(query_vec, vec) if vec else (round(1.0 - dist / 64.0, 4))

        # 优先按哈希距离近、其次按向量相似度高排序
        if (dist < best_dist) or (dist == best_dist and sim > best_sim):
            best_dist = dist
            best_sim = sim
            best_hit = item

    # 一级精确/微改复用命中（dHash 汉明距离 <= 8）或二级高度相似命中（向量相似度 >= 0.95）
    if best_hit and (best_dist <= 8 or best_sim >= 0.95):
        matched_date = best_hit.get("accident_date", "")
        reported_date = (req.reported_time or "")[:10]
        same_day = bool(matched_date and reported_date and matched_date == reported_date)
        same_plate = bool(req.plate_number and best_hit.get("plate_number") == req.plate_number)

        conf = 0.94 if best_dist <= 5 else 0.86
        reason = (
            f"与历史案件 {best_hit['case_id']}（{matched_date}）高度重合"
            f"（哈希汉明距离={best_dist}，特征相似度={best_sim:.2f}）"
        )
        if same_day and same_plate:
            return EvidenceNode(
                node_id="E3_cross_case",
                evidence_type="cross_case_retrieval",
                source_group=req.photo_id,
                verdict="unverifiable",
                risk_direction="neutral",
                confidence=0.60,
                summary=reason + "，但事故日期与车牌一致，可能为同案重复提交，建议人工确认。",
                details={
                    "photo_id": req.photo_id,
                    "matched_case_id": best_hit["case_id"],
                    "matched_date": matched_date,
                    "hash_distance": best_dist,
                    "vector_similarity": best_sim,
                    "query_dhash": query_hash,
                },
                status="ok",
            )

        return EvidenceNode(
            node_id="E3_cross_case",
            evidence_type="cross_case_retrieval",
            source_group=req.photo_id,
            verdict="suspicious",
            risk_direction="fraud_risk",
            confidence=conf,
            summary=reason + "，存在显著跨案旧图复用欺诈嫌疑。",
            details={
                "photo_id": req.photo_id,
                "matched_case_id": best_hit["case_id"],
                "matched_date": matched_date,
                "matched_plate": best_hit.get("plate_number"),
                "hash_distance": best_dist,
                "vector_similarity": best_sim,
                "query_dhash": query_hash,
            },
            status="ok",
        )

    return EvidenceNode(
        node_id="E3_cross_case",
        evidence_type="cross_case_retrieval",
        source_group=req.photo_id,
        verdict="normal",
        risk_direction="support_claim",
        confidence=0.85,
        summary=f"已检索历史案卷库（共 {len(history)} 案），未发现同图复用或高度相似历史案件。",
        details={
            "photo_id": req.photo_id,
            "searched_cases": len(history),
            "min_hash_distance": best_dist,
            "max_similarity": best_sim,
            "query_dhash": query_hash,
        },
        status="ok",
    )
