from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.schemas import EvidenceNode, ImageCheckRequest
from app.services.vision.image_io import (
    PROJECT_ROOT,
    assess_image_quality,
    load_image_bytes,
    open_pil_image,
    save_annotated_image,
)

DEFAULT_MODEL_PATH = Path(
    os.getenv("YOLO_DAMAGE_MODEL_PATH", str(PROJECT_ROOT / "models" / "best_car_damage.pt"))
)

# 将 VehicleDamageDetector (YOLOv8 17类真实标签) 100% 精准映射到 parts_price_catalog.json 标准编码与中文名
LABEL_TO_PART: Dict[str, Tuple[str, str]] = {
    "bodypanel-dent": ("body_panel", "车身侧围面板"),
    "front-windscreen-damage": ("front_windshield", "前挡风玻璃"),
    "headlight-damage": ("headlight", "前大灯总成"),
    "rear-windscreen-damage": ("rear_windshield", "后挡风玻璃"),
    "runningboard-dent": ("running_board", "门槛边梁（底大边）"),
    "sidemirror-damage": ("side_mirror", "外后视镜"),
    "signlight-damage": ("signal_light", "转向/示宽灯"),
    "taillight-damage": ("taillight", "尾灯总成"),
    "bonnet-dent": ("hood", "前机舱盖（引擎盖）"),
    "boot-dent": ("trunk_lid", "后备箱盖"),
    "doorouter-dent": ("front_door", "车门外板"),
    "fender-dent": ("fender", "前翼子板（叶子板）"),
    "front-bumper-dent": ("front_bumper", "前保险杠"),
    "pillar-dent": ("pillar", "车身立柱（A/B/C柱）"),
    "quaterpanel-dent": ("quarter_panel", "后翼子板（侧围后板）"),
    "rear-bumper-dent": ("rear_bumper", "后保险杠"),
    "roof-dent": ("roof", "车顶盖"),
}

_YOLO_MODEL_CACHE = None


def _map_label(raw_label: str) -> Tuple[str, str]:
    key = raw_label.strip().lower().replace(" ", "-")
    if key in LABEL_TO_PART:
        return LABEL_TO_PART[key]
    for k, v in LABEL_TO_PART.items():
        if k in key or key in k:
            return v
    if "bumper" in key:
        return ("rear_bumper", "后保险杠") if "rear" in key else ("front_bumper", "前保险杠")
    if "door" in key:
        return ("rear_door", "后车门") if "rear" in key else ("front_door", "前车门")
    if "light" in key or "lamp" in key:
        return ("taillight", "尾灯总成") if "tail" in key else ("headlight", "前大灯总成")
    if "glass" in key or "windscreen" in key or "windshield" in key:
        return ("rear_windshield", "后挡风玻璃") if "rear" in key else ("front_windshield", "前挡风玻璃")
    if "mirror" in key:
        return ("side_mirror", "外后视镜")
    if "fender" in key:
        return ("fender", "翼子板（叶子板）")
    if "hood" in key or "bonnet" in key:
        return ("hood", "前机舱盖（引擎盖）")
    if "roof" in key:
        return ("roof", "车顶盖")
    return (key.replace("-", "_"), raw_label)


def _estimate_severity(box_area_ratio: float, conf: float) -> str:
    if box_area_ratio >= 0.14 or (box_area_ratio >= 0.08 and conf >= 0.85):
        return "severe"
    if box_area_ratio >= 0.04:
        return "moderate"
    return "minor"


def _get_yolo_model():
    global _YOLO_MODEL_CACHE
    if _YOLO_MODEL_CACHE is not None:
        return _YOLO_MODEL_CACHE
    if not DEFAULT_MODEL_PATH.exists():
        return None
    from ultralytics import YOLO

    _YOLO_MODEL_CACHE = YOLO(str(DEFAULT_MODEL_PATH))
    return _YOLO_MODEL_CACHE


def _draw_boxes(pil_img, detections: List[Dict[str, Any]]):
    from PIL import ImageDraw

    canvas = pil_img.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = f"{det['part_code']} ({det['severity']}) {det['confidence']:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline=(235, 45, 45), width=4)
        text_y = max(0, y1 - 18)
        draw.rectangle([x1, text_y, min(canvas.width, x1 + len(label) * 7 + 8), text_y + 18], fill=(235, 45, 45))
        draw.text((x1 + 4, text_y + 2), label, fill=(255, 255, 255))
    return canvas


def run_damage_detection(req: ImageCheckRequest) -> EvidenceNode:
    raw = load_image_bytes(req.image_path, req.image_base64)
    if raw is None:
        return EvidenceNode(
            node_id="E5_damage",
            evidence_type="damage_detection",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.30,
            summary="未接收到可读图片文件，无法执行车辆损伤检测。",
            details={"photo_id": req.photo_id, "reason": "image_not_provided"},
            status="missing_input",
        )

    ok_quality, reason, q_metrics = assess_image_quality(raw)
    if not ok_quality:
        return EvidenceNode(
            node_id="E5_damage",
            evidence_type="damage_detection",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.35,
            summary=f"{reason}，请补拍清晰近景受损部位照片。",
            details={"photo_id": req.photo_id, "quality_metrics": q_metrics, "detected_damages": []},
            status="missing_input",
        )

    # 尝试加载真实 YOLOv8 权重推理
    try:
        model = _get_yolo_model()
    except ImportError:
        return EvidenceNode(
            node_id="E5_damage",
            evidence_type="damage_detection",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.0,
            summary="服务端尚未安装 ultralytics 依赖，暂无法执行 YOLOv8 车损推理。",
            details={"photo_id": req.photo_id, "hint": "请执行 pip install ultralytics 并放置 models/best_car_damage.pt"},
            status="tool_error",
        )

    if model is None:
        return EvidenceNode(
            node_id="E5_damage",
            evidence_type="damage_detection",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.0,
            summary=f"未找到 YOLOv8 权重文件：{DEFAULT_MODEL_PATH.name}，请先下载权重放到 claim_agent/models/ 目录。",
            details={
                "photo_id": req.photo_id,
                "expected_model_path": str(DEFAULT_MODEL_PATH),
                "download_repo": "https://github.com/KothakapuAkshayaReddy/VehicleDamageDetector",
            },
            status="tool_error",
        )

    img = open_pil_image(raw)
    w, h = img.size
    img_area = float(max(1, w * h))

    results = model.predict(source=img, conf=0.25, verbose=False)
    detections: List[Dict[str, Any]] = []
    if results and len(results) > 0:
        res0 = results[0]
        names = res0.names or {}
        for box in res0.boxes:
            cls_id = int(box.cls[0].item())
            conf = round(float(box.conf[0].item()), 4)
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            raw_label = str(names.get(cls_id, f"class_{cls_id}"))
            part_code, part_name = _map_label(raw_label)
            area_ratio = ((x2 - x1) * (y2 - y1)) / img_area
            severity = _estimate_severity(area_ratio, conf)
            detections.append(
                {
                    "raw_label": raw_label,
                    "part_code": part_code,
                    "part_name": part_name,
                    "severity": severity,
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2],
                    "area_ratio": round(area_ratio, 4),
                }
            )

    if not detections:
        return EvidenceNode(
            node_id="E5_damage",
            evidence_type="damage_detection",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.45,
            summary="未在当前照片中检出明显可见车身损伤，可能因拍摄角度或光线遮挡，请补拍受损部位近景特写。",
            details={"photo_id": req.photo_id, "detected_damages": [], "suggested_retake": "受损部位45度近景特写"},
            status="missing_input",
        )

    annotated_img = _draw_boxes(img, detections)
    annotated_url = save_annotated_image(annotated_img, f"{req.claim_id}_{req.photo_id}_yolo.jpg")
    avg_conf = round(sum(d["confidence"] for d in detections) / len(detections), 4)
    part_summary = "、".join(f"{d['part_name']}({d['severity']})" for d in detections[:4])

    return EvidenceNode(
        node_id="E5_damage",
        evidence_type="damage_detection",
        source_group=req.photo_id,
        verdict="normal",
        risk_direction="support_claim",
        confidence=avg_conf,
        summary=f"YOLOv8 检出 {len(detections)} 处可见车身损伤：{part_summary}（内部损伤与修换方案需后续核损确认）。",
        details={"photo_id": req.photo_id, "detected_damages": detections},
        annotated_image_url=annotated_url,
        status="ok",
    )
