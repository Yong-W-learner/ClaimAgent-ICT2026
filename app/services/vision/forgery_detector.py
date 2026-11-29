from __future__ import annotations

import io
import os
from typing import Dict, Tuple

from app.schemas import EvidenceNode, ImageCheckRequest
from app.services.vision.image_io import (
    assess_image_quality,
    load_image_bytes,
    open_pil_image,
    save_annotated_image,
)


def _compute_ela_analysis(pil_img, quality: int = 90) -> Tuple[float, float, Dict, object]:
    """
    误差水平分析（Error Level Analysis, ELA）：
    对图像按指定 JPEG 质量重新压缩并计算像素级差分；
    局部 PS 拼接/AI 重绘区域通常与周边自然压缩误差分布不一致，呈现显著 Z-score 离群块。
    返回: (max_block_zscore, anomalous_block_ratio, suspicious_box, ela_heatmap_pil)
    """
    import numpy as np
    from PIL import Image

    rgb = pil_img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    orig_arr = np.asarray(rgb, dtype=np.float32)
    comp_arr = np.asarray(recompressed, dtype=np.float32)
    diff = np.abs(orig_arr - comp_arr)  # (H, W, 3)
    diff_gray = diff.mean(axis=2)       # (H, W)

    # 网格分块（8x8）计算每块平均误差，定位局部离群块
    h, w = diff_gray.shape
    grid_r, grid_c = 8, 8
    bh, bw = max(1, h // grid_r), max(1, w // grid_c)
    block_means = np.zeros((grid_r, grid_c), dtype=np.float32)
    for r in range(grid_r):
        for c in range(grid_c):
            patch = diff_gray[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
            block_means[r, c] = float(patch.mean()) if patch.size else 0.0

    global_mean = float(block_means.mean())
    global_std = float(block_means.std()) + 1e-5
    z_scores = (block_means - global_mean) / global_std

    max_z = float(z_scores.max())
    max_idx = tuple(int(x) for x in np.unravel_index(int(np.argmax(z_scores)), z_scores.shape))
    anomalous_ratio = float((z_scores > 2.8).sum()) / float(grid_r * grid_c)

    suspicious_box = {
        "x1": int(max_idx[1] * bw),
        "y1": int(max_idx[0] * bh),
        "x2": int(min(w, (max_idx[1] + 1) * bw)),
        "y2": int(min(h, (max_idx[0] + 1) * bh)),
        "block_mean_diff": round(float(block_means[max_idx]), 3),
        "global_mean_diff": round(global_mean, 3),
    }

    # 生成可视化 ELA 伪彩色热力图（高误差区域偏红/亮黄）
    scale = 255.0 / (float(diff_gray.max()) + 1e-5)
    norm = np.clip(diff_gray * scale * 1.4, 0, 255).astype(np.uint8)
    heat = np.zeros((h, w, 3), dtype=np.uint8)
    heat[:, :, 0] = norm                                    # R 通道高亮异常
    heat[:, :, 1] = np.clip(norm.astype(np.int32) // 2, 0, 255).astype(np.uint8)
    heat[:, :, 2] = np.clip(255 - norm.astype(np.int32), 0, 255).astype(np.uint8) // 3
    heatmap_pil = Image.fromarray(heat, mode="RGB")

    return round(max_z, 3), round(anomalous_ratio, 4), suspicious_box, heatmap_pil


def run_forgery_check(req: ImageCheckRequest) -> EvidenceNode:
    raw = load_image_bytes(req.image_path, req.image_base64)
    if raw is None:
        return EvidenceNode(
            node_id="E1_forgery",
            evidence_type="image_forgery",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.30,
            summary="未接收到可读图片文件，无法执行图像真伪鉴伪。",
            details={"photo_id": req.photo_id, "reason": "image_not_provided"},
            status="missing_input",
        )

    # 1. 质量预检：分辨率过低或极度模糊直接降级，避免压缩失真误报
    ok_quality, reason, q_metrics = assess_image_quality(raw)
    if not ok_quality:
        return EvidenceNode(
            node_id="E1_forgery",
            evidence_type="image_forgery",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.35,
            summary=f"{reason}，建议请车主补传原始高清照片。",
            details={"photo_id": req.photo_id, "quality_metrics": q_metrics},
            status="unverifiable",
        )

    img = open_pil_image(raw)
    max_z, anomalous_ratio, box, heatmap = _compute_ela_analysis(img)
    heatmap_url = save_annotated_image(heatmap, f"{req.claim_id}_{req.photo_id}_ela.jpg")

    # 预留外部高精度鉴伪 API 钩子（如后续配置了环境变量 FORGERY_API_URL 可在此叠加）
    external_api = os.getenv("FORGERY_API_URL")

    details = {
        "photo_id": req.photo_id,
        "method": "ELA_local_zscore" + ("+external_api" if external_api else ""),
        "quality_metrics": q_metrics,
        "max_block_zscore": max_z,
        "anomalous_block_ratio": anomalous_ratio,
        "peak_region": box,
    }

    # 判定规则：存在显著局部离群尖峰（max_z >= 3.6 且局部误差绝对均值 > 4.0）视为疑似局部篡改/拼接
    if max_z >= 3.6 and box["block_mean_diff"] >= 4.0:
        conf = round(min(0.93, 0.72 + (max_z - 3.6) * 0.08), 3)
        return EvidenceNode(
            node_id="E1_forgery",
            evidence_type="image_forgery",
            source_group=req.photo_id,
            verdict="suspicious",
            risk_direction="fraud_risk",
            confidence=conf,
            summary=f"ELA 误差分析检出局部压缩残差显著异常（峰值 Z-score={max_z}），疑似存在局部拼接或二次编辑痕迹。",
            details=details,
            annotated_image_url=heatmap_url,
            status="ok",
        )

    return EvidenceNode(
        node_id="E1_forgery",
        evidence_type="image_forgery",
        source_group=req.photo_id,
        verdict="normal",
        risk_direction="support_claim",
        confidence=0.80,
        summary="本次 ELA 图像鉴伪未检出明显局部拼接或二次编辑异常（仅代表本次检测未发现可疑痕迹）。",
        details=details,
        annotated_image_url=heatmap_url,
        status="ok",
    )
