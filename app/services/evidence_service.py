from __future__ import annotations

import base64
import io
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.schemas import EvidenceNode, ImageCheckRequest, CrossCaseRequest
from app.services.metadata_gps import extract_gps, check_location

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
HISTORY_CASES_PATH = DATA_DIR / "history_cases.json"


def _load_history_cases() -> List[Dict]:
    with HISTORY_CASES_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_image_bytes(image_base64: Optional[str]) -> bytes:
    """接收原图 Base64，转换成图片字节，不依赖本地路径。"""
    if not image_base64:
        raise ValueError("请提供原图的 image_base64")

    # 第一版限制原图最大 10 MiB。
    max_bytes = 10 * 1024 * 1024

    # 同时支持纯 Base64 和 data:image/jpeg;base64,... 格式。
    content = image_base64
    if content.startswith("data:"):
        header, separator, content = content.partition(",")
        if not separator or ";base64" not in header:
            raise ValueError("图片 Data URL 格式错误")

    # 允许编码内容中存在换行。
    content = "".join(content.split())

    if len(content) > 4 * ((max_bytes + 2) // 3):
        raise ValueError("图片超过 10 MiB，请上传较小的原图")

    try:
        raw = base64.b64decode(content, validate=True)
    except ValueError as exc:
        raise ValueError("image_base64 格式错误") from exc

    if not raw:
        raise ValueError("图片内容为空")

    if len(raw) > max_bytes:
        raise ValueError("图片超过 10 MiB")

    return raw


def _extract_basic_exif(
    image_path: Optional[str],
    image_base64: Optional[str],
) -> Dict[str, Any]:
    """读取原图 EXIF；保留旧函数参数，现阶段只使用 Base64。"""
    from PIL import Image, UnidentifiedImageError

    raw = _load_image_bytes(image_base64)

    try:
        with Image.open(io.BytesIO(raw)) as img:
            exif = img.getexif()

            if not exif:
                return {}

            # DateTimeOriginal 通常位于 Exif 子目录。
            exif_ifd = exif.get_ifd(0x8769)

            result: Dict[str, Any] = {}

            fields = {
                "Make": exif.get(0x010F),
                "Model": exif.get(0x0110),
                "Software": exif.get(0x0131),
                "DateTime": exif.get(0x0132),
                "DateTimeOriginal": exif_ifd.get(
                    0x9003, exif.get(0x9003)
                ),
                "OffsetTimeOriginal": exif_ifd.get(
                    0x9011, exif.get(0x9011)
                ),
            }

            for name, value in fields.items():
                if value is not None:
                    if isinstance(value, bytes):
                        value = value.decode(
                            "utf-8", errors="replace"
                        )
                    text = str(value).strip().strip("\x00")
                    if text:
                        result[name] = text

            result["GPS"] = extract_gps(exif)
            return result

    except UnidentifiedImageError as exc:
        raise ValueError("上传内容不是可识别的图片") from exc
    except (OSError, SyntaxError) as exc:
        raise ValueError("图片损坏或元数据无法解析") from exc


def check_image_forgery(req: ImageCheckRequest) -> EvidenceNode:
    """E1 图像真伪检测（成员 B 在此替换为真实 AIGC/篡改检测模型或 API）。"""
    if req.mock_scenario == "ai_forged":
        return EvidenceNode(
            node_id="E1_forgery",
            evidence_type="image_forgery",
            source_group=req.photo_id,
            verdict="suspicious",
            risk_direction="fraud_risk",
            confidence=0.91,
            summary="检测到前保险杠受损区域存在明显局部拼接与高频噪声异常，疑似二次编辑伪造。",
            details={"photo_id": req.photo_id, "forgery_type": "local_splice_or_inpainting", "region": "front_bumper"},
            status="ok",
        )
    if req.mock_scenario == "missing_angle":
        return EvidenceNode(
            node_id="E1_forgery",
            evidence_type="image_forgery",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.30,
            summary="图片分辨率较低或压缩严重，无法可靠判断是否存在篡改，建议补传原图。",
            details={"photo_id": req.photo_id, "reason": "low_resolution_or_compressed"},
            status="unverifiable",
        )

    if req.mock_scenario in ("normal_scratch", "reused_photo"):
        return EvidenceNode(
            node_id="E1_forgery",
            evidence_type="image_forgery",
            source_group=req.photo_id,
            verdict="normal",
            risk_direction="support_claim",
            confidence=0.82,
            summary="本次图像鉴伪未检出明显 AI 生成或局部拼接篡改痕迹。",
            details={"photo_id": req.photo_id, "note": "未检出异常仅代表本次检测未发现可疑痕迹"},
            status="ok",
        )

    from app.services.vision.forgery_detector import run_forgery_check
    return run_forgery_check(req)


def check_exif_metadata(req: ImageCheckRequest) -> EvidenceNode:
    """E2 EXIF 元数据校验（缺失仅记为 unverifiable，防微信转发误杀）。"""
    if req.mock_scenario == "reused_photo":
        return EvidenceNode(
            node_id="E2_exif",
            evidence_type="exif_metadata",
            source_group=req.photo_id,
            verdict="suspicious",
            risk_direction="fraud_risk",
            confidence=0.84,
            summary="原图 EXIF 拍摄时间（2025-09-12）显著早于本次报案时间，存在旧图复用嫌疑。",
            details={
                "photo_id": req.photo_id,
                "exif_time": "2025-09-12 16:18:05",
                "reported_time": req.reported_time or "2026-11-20 14:30:00",
                "time_gap_days": 434,
            },
            status="ok",
        )

    try:
        exif = _extract_basic_exif(
            req.image_path,
            req.image_base64,
        )
    except ValueError as exc:
        return EvidenceNode(
            node_id="E2_exif",
            evidence_type="exif_metadata",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.0,
            summary=str(exc),
            details={
                "photo_id": req.photo_id,
                "assertions": [],
            },
            status=(
                "missing_input"
                if not req.image_base64
                else "tool_error"
            ),
        )
    from datetime import datetime, timedelta
    import re

    details = {
        "photo_id": req.photo_id,
        "exif": exif,
        "accident_time": req.accident_time,
        "reported_time": req.reported_time,
        "assertions": [],
        "note": "EXIF 是文件记录的信息，可能被修改，不等于真实拍摄事实。",
    }

    location = check_location(
        exif.get("GPS", {"status": "missing", "summary": "照片没有 GPS 信息，地点无法核验。"}),
        req,
    )
    details["location_check"] = location

    # 时间与地点分别核验，缺失一项不遮蔽另一项的异常。
    def result(summary, verdict="unverifiable",
               direction="neutral", confidence=0.0,
               status="unverifiable"):
        details["time_check"] = {
            "status": status, "verdict": verdict, "summary": summary,
        }
        summary += " " + location["summary"]
        if location["status"] == "suspicious":
            verdict, direction, confidence, status = "suspicious", "fraud_risk", max(confidence, 0.6), "ok"
        elif status != "ok" and location["status"] == "normal":
            # 只完成地点检查，整体不声称时间已通过。
            verdict, direction, confidence, status = "normal", "neutral", 0.5, "ok"
        return EvidenceNode(
            node_id="E2_exif",
            evidence_type="exif_metadata",
            source_group=req.photo_id,
            verdict=verdict,
            risk_direction=direction,
            confidence=confidence,
            summary=summary,
            details=details,
            status=status,
        )

    # 1. 没有原始拍摄时间，不能用文件修改时间代替。
    raw_capture_time = exif.get("DateTimeOriginal")

    if not raw_capture_time:
        return result(
            "未读取到原始拍摄时间，无法核验照片与事故的时间关系。"
        )

    try:
        capture_time = datetime.strptime(
            raw_capture_time,
            "%Y:%m:%d %H:%M:%S",
        )
    except ValueError:
        return result(
            "EXIF 原始拍摄时间格式无效，无法比较。"
        )

    details["capture_time_raw"] = raw_capture_time

    # 2. 事故时间必须由调用方提供。
    if not req.accident_time:
        return result(
            "已读取拍摄时间，请补充事故发生时间。",
            status="missing_input",
        )

    try:
        accident_time = datetime.fromisoformat(
            req.accident_time.replace("Z", "+00:00")
        )
    except ValueError:
        return result(
            "事故时间格式无效，请使用例如 "
            "2024-08-07T10:20:00+08:00 的格式。"
        )

    if accident_time.utcoffset() is None:
        return result(
            "事故时间缺少时区，请在末尾添加例如 +08:00。"
        )

    # 3. 优先用照片自己的时区，没有时才使用补充时区。
    exif_offset = exif.get("OffsetTimeOriginal")
    capture_offset = exif_offset or req.capture_timezone

    if not capture_offset:
        return result(
            "已读取拍摄时间，但照片没有记录时区；"
            "请提供 capture_timezone 后再比较。"
        )

    if not re.fullmatch(
        r"[+-](?:[01]\d|2[0-3]):[0-5]\d",
        capture_offset,
    ):
        return result(
            "拍摄时区格式无效，应为例如 +08:00。"
        )

    details["timezone_source"] = (
        "exif" if exif_offset else "user_provided"
    )

    capture_time = datetime.fromisoformat(
        capture_time.isoformat() + capture_offset
    )

    details["capture_time"] = capture_time.isoformat()
    details["timezone_assumed"] = not bool(exif_offset)

    # 4. 时间差：正数为事故后拍摄，负数为事故前拍摄。
    difference = capture_time - accident_time

    details["time_diff_minutes"] = round(
        difference.total_seconds() / 60,
        2,
    )

    # 演示阶段的规则参数，后续可移到配置文件。
    tolerance = timedelta(minutes=10)
    details["tolerance_minutes"] = 10

    timezone_note = (
        ""
        if exif_offset
        else "本次比较使用补充提供的拍摄时区。"
    )

    # 这里只表达 EXIF 记录的日期，不能证明日期一定真实。
    details["assertions"] = [
        {
            "subject": f"photo:{req.photo_id}",
            "predicate": "capture_date",
            "value": capture_time.date().isoformat(),
        }
    ]

    if difference < -tolerance:
        return result(
            "照片记录的拍摄时间早于事故时间，"
            "超过10分钟容忍范围，"
            "请核实是否为旧照片或设备时间不准确。"
            + timezone_note,
            verdict="suspicious",
            direction="fraud_risk",
            confidence=0.6,
            status="ok",
        )

    if difference > tolerance:
        return result(
            "照片记录的拍摄时间晚于事故时间，"
            "可能为事故后补拍；仅凭时间差不能认定异常。"
            + timezone_note,
            verdict="normal",
            direction="neutral",
            confidence=0.5,
            status="ok",
        )

    return result(
        "照片记录的拍摄时间与事故时间相差不超过10分钟，"
        "本次时间校验未发现明显差异。"
        + timezone_note,
        verdict="normal",
        direction="support_claim",
        confidence=0.6,
        status="ok",
    )


def check_cross_case_retrieval(req: ImageCheckRequest) -> EvidenceNode:
    """E3 文件指纹、感知哈希与真实视觉向量检索。"""
    if req.mock_scenario == "reused_photo":
        hit = _load_history_cases()[0]
        return EvidenceNode(
            node_id="E3_cross_case",
            evidence_type="cross_case_retrieval",
            source_group=req.photo_id,
            verdict="suspicious",
            risk_direction="fraud_risk",
            confidence=0.92,
            summary=f"照片与历史案件 {hit['case_id']}（{hit['accident_date']}）高度重合，疑似同图跨案复用。",
            details={
                "photo_id": req.photo_id,
                "matched_case_id": hit["case_id"],
                "matched_date": hit["accident_date"],
                "phash_distance": 2,
                "vector_similarity": 0.96,
            },
            status="ok",
        )

    # 模拟场景只供旧演示回归；真实请求必须读取原图并检索持久索引。
    if req.mock_scenario in ("normal_scratch", "missing_angle", "ai_forged"):
        return EvidenceNode(
            node_id="E3_cross_case", evidence_type="cross_case_retrieval",
            source_group=req.photo_id, verdict="normal", risk_direction="neutral",
            confidence=0.0, summary="模拟场景：未设置历史同图命中。",
            details={"mock": True, "assertions": []}, status="ok",
        )
    try:
        from app.services.cross_case import ImageIndex
        raw = _load_image_bytes(req.image_base64)
        query = req if isinstance(req, CrossCaseRequest) else CrossCaseRequest(**req.model_dump())
        details = ImageIndex().search(query, raw)
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        return EvidenceNode(
            node_id="E3_cross_case", evidence_type="cross_case_retrieval",
            source_group=req.photo_id, verdict="unverifiable", risk_direction="neutral",
            confidence=0.0, summary=f"跨案检索未完成：{exc}",
            details={"assertions": []}, status="missing_input" if not req.image_base64 else "tool_error",
        )
    details["photo_id"] = req.photo_id
    details["assertions"] = []
    risk_hits = [m for m in details["matches"] if m["match_type"] in ("cross_case_exact", "cross_case_near_duplicate")]
    if risk_hits:
        hit = risk_hits[0]
        details.update(matched_case_id=hit["case_id"], matched_date=hit["accident_date"],
                       phash_distance=hit["phash_distance"], vector_similarity=hit["vector_similarity"])
        exact = hit["match_type"] == "cross_case_exact"
        summary = (f"照片与历史案件 {hit['case_id']} 的文件完全一致，需核实是否为同一事故关联材料。"
                   if exact else f"照片与历史案件 {hit['case_id']} 的感知指纹接近，存在复用疑点，需核对车牌、损伤及背景细节。")
        verdict, direction, confidence, status = "suspicious", "fraud_risk", 0.9 if exact else 0.6, "ok"
    elif details["searched_images"] == 0:
        summary = "历史图片索引为空，请先入库真实历史图片；尚未完成跨案比对。"
        verdict, direction, confidence, status = "unverifiable", "neutral", 0.0, "unverifiable"
    else:
        summary = ("召回视觉相似或关联图片，请核实；不能仅凭相似度认定跨案复用。"
                   if details["matches"] else "本次历史图库检索未召回达到阈值的图片，不代表照片从未被使用。")
        verdict, direction, confidence, status = "normal", "neutral", 0.0, "ok"
    return EvidenceNode(
        node_id="E3_cross_case", evidence_type="cross_case_retrieval",
        source_group=req.photo_id, verdict=verdict, risk_direction=direction,
        confidence=confidence, summary=summary, details=details, status=status,
    )


def check_vehicle_damage(req: ImageCheckRequest) -> EvidenceNode:
    """E5 YOLOv8 车辆损伤检测（成员 B 在此加载 best_car_damage.pt 并输出标注图 URL）。"""
    if req.mock_scenario == "missing_angle":
        return EvidenceNode(
            node_id="E5_damage",
            evidence_type="damage_detection",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.35,
            summary="拍摄角度受限，未拍清左前保险杠完整受损区域，请补拍左前45度近景特写。",
            details={"photo_id": req.photo_id, "detected_damages": [], "suggested_retake": "左前保险杠45度特写"},
            status="missing_input",
        )

    if req.mock_scenario in ("normal_scratch", "reused_photo", "ai_forged"):
        detected = [
            {"part_code": "front_bumper", "part_name": "前保险杠", "severity": "minor", "confidence": 0.89},
            {"part_code": "headlight", "part_name": "前大灯总成", "severity": "minor", "confidence": 0.78},
        ]
        return EvidenceNode(
            node_id="E5_damage",
            evidence_type="damage_detection",
            source_group=req.photo_id,
            verdict="normal",
            risk_direction="support_claim",
            confidence=0.87,
            summary="YOLOv8 检出前保险杠轻微剐蹭及前大灯轻微划痕，受损部位清晰可见。",
            details={"photo_id": req.photo_id, "detected_damages": detected},
            annotated_image_url=f"/static/annotated/{req.claim_id}_{req.photo_id}.jpg",
            status="ok",
        )

    from app.services.vision.damage_detector import run_damage_detection
    return run_damage_detection(req)
