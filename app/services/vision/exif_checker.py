from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from app.schemas import EvidenceNode, ImageCheckRequest
from app.services.vision.image_io import load_image_bytes, open_pil_image

EDIT_SOFTWARE_KEYWORDS = [
    "photoshop",
    "adobe",
    "meitu",
    "snapseed",
    "lightroom",
    "gimp",
    "picsart",
    "xingtu",
    "醒图",
    "美图",
    "midjourney",
    "stable diffusion",
    "dall-e",
    "comfyui",
    "jimeng",
]


def _parse_datetime(dt_str: Optional[str]) -> Optional[datetime]:
    if not dt_str:
        return None
    s = dt_str.strip().replace("/", "-")
    # EXIF 格式通常是 2025:09:12 16:18:05
    if len(s) >= 10 and s[4] == ":" and s[7] == ":":
        s = s[:4] + "-" + s[5:7] + "-" + s[8:]
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s[: len(fmt) + 2].strip(), fmt)
        except ValueError:
            continue
    return None


def _extract_with_exiftool(raw_bytes: bytes) -> Dict[str, Any]:
    if not shutil.which("exiftool"):
        return {}
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        proc = subprocess.run(
            ["exiftool", "-j", "-n", tmp_path],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            arr = json.loads(proc.stdout)
            if arr and isinstance(arr, list):
                meta = arr[0]
                keys = [
                    "DateTimeOriginal",
                    "CreateDate",
                    "ModifyDate",
                    "Make",
                    "Model",
                    "Software",
                    "GPSLatitude",
                    "GPSLongitude",
                ]
                return {k: meta[k] for k in keys if k in meta and meta[k] not in (None, "")}
    except Exception:
        return {}
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)
    return {}


def _dms_to_decimal(dms, ref: str) -> Optional[float]:
    try:
        deg = float(dms[0])
        minute = float(dms[1])
        sec = float(dms[2])
        val = deg + minute / 60.0 + sec / 3600.0
        if ref in ("S", "W"):
            val = -val
        return round(val, 6)
    except Exception:
        return None


def _extract_with_pillow(raw_bytes: bytes) -> Dict[str, Any]:
    try:
        from PIL import ExifTags

        img = open_pil_image(raw_bytes)
        exif_raw = img.getexif()
        if not exif_raw:
            return {}
        tag_map = ExifTags.TAGS
        result: Dict[str, Any] = {}
        for k, v in exif_raw.items():
            name = tag_map.get(k, str(k))
            if name in ("DateTimeOriginal", "DateTime", "DateTimeDigitized", "Make", "Model", "Software"):
                result[name] = str(v).strip()

        # 尝试提取 EXIF 子 IFD（DateTimeOriginal 常位于 ExifIFD 0x8769）
        try:
            exif_ifd = exif_raw.get_ifd(0x8769)
            for k, v in exif_ifd.items():
                name = tag_map.get(k, str(k))
                if name in ("DateTimeOriginal", "DateTimeDigitized") and name not in result:
                    result[name] = str(v).strip()
        except Exception:
            pass

        # 尝试提取 GPS IFD (0x8825)
        try:
            gps_ifd = exif_raw.get_ifd(0x8825)
            if gps_ifd:
                gps_tags = {ExifTags.GPSTAGS.get(k, str(k)): v for k, v in gps_ifd.items()}
                if "GPSLatitude" in gps_tags and "GPSLatitudeRef" in gps_tags:
                    result["GPSLatitude"] = _dms_to_decimal(gps_tags["GPSLatitude"], str(gps_tags["GPSLatitudeRef"]))
                if "GPSLongitude" in gps_tags and "GPSLongitudeRef" in gps_tags:
                    result["GPSLongitude"] = _dms_to_decimal(gps_tags["GPSLongitude"], str(gps_tags["GPSLongitudeRef"]))
        except Exception:
            pass

        return result
    except Exception:
        return {}


def extract_exif_metadata(raw_bytes: bytes) -> Tuple[Dict[str, Any], str]:
    meta = _extract_with_exiftool(raw_bytes)
    if meta:
        return meta, "exiftool"
    meta = _extract_with_pillow(raw_bytes)
    return meta, "pillow"


def run_exif_check(req: ImageCheckRequest) -> EvidenceNode:
    raw = load_image_bytes(req.image_path, req.image_base64)
    if raw is None:
        return EvidenceNode(
            node_id="E2_exif",
            evidence_type="exif_metadata",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.30,
            summary="未接收到可读图片文件，无法执行 EXIF 元数据校验。",
            details={"photo_id": req.photo_id, "reason": "image_not_provided"},
            status="missing_input",
        )

    meta, extractor = extract_exif_metadata(raw)
    if not meta:
        return EvidenceNode(
            node_id="E2_exif",
            evidence_type="exif_metadata",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.40,
            summary="图片缺失 EXIF 元数据（可能经微信等通讯工具压缩），标记为无法核验，不直接判为异常。",
            details={"photo_id": req.photo_id, "extractor": extractor, "exif_found": False},
            status="unverifiable",
        )

    software = str(meta.get("Software", "")).lower()
    hit_edit_sw = [kw for kw in EDIT_SOFTWARE_KEYWORDS if kw in software]

    exif_time_str = str(meta.get("DateTimeOriginal") or meta.get("CreateDate") or meta.get("DateTime") or "")
    exif_dt = _parse_datetime(exif_time_str)
    rep_dt = _parse_datetime(req.reported_time)

    risk_clues = []
    time_gap_hours: Optional[float] = None
    if exif_dt and rep_dt:
        # 正数表示拍摄早于报案时间
        time_gap_hours = round((rep_dt - exif_dt).total_seconds() / 3600.0, 2)
        if time_gap_hours > 48.0:
            risk_clues.append(f"原图拍摄时间（{exif_time_str}）早于报案时间 {time_gap_hours / 24.0:.1f} 天，疑似旧图")
        elif time_gap_hours < -24.0:
            risk_clues.append(f"原图拍摄时间晚于报案时间 {abs(time_gap_hours) / 24.0:.1f} 天（可能为事后补拍，需结合其他证据）")

    if hit_edit_sw:
        risk_clues.append(f"EXIF 软件字段包含图像编辑/生成工具标识：{meta.get('Software')}")

    details = {
        "photo_id": req.photo_id,
        "extractor": extractor,
        "exif": meta,
        "reported_time": req.reported_time,
        "time_gap_hours": time_gap_hours,
        "edit_software_hits": hit_edit_sw,
    }

    # 判定逻辑：拍摄显著早于报案(>48h)或命中修图/AIGC软件 -> suspicious / fraud_risk
    if (time_gap_hours is not None and time_gap_hours > 48.0) or hit_edit_sw:
        conf = 0.88 if (time_gap_hours is not None and time_gap_hours > 48.0 and hit_edit_sw) else 0.82
        return EvidenceNode(
            node_id="E2_exif",
            evidence_type="exif_metadata",
            source_group=req.photo_id,
            verdict="suspicious",
            risk_direction="fraud_risk",
            confidence=conf,
            summary="；".join(risk_clues) + "。",
            details=details,
            status="ok",
        )

    if time_gap_hours is not None and time_gap_hours < -24.0:
        return EvidenceNode(
            node_id="E2_exif",
            evidence_type="exif_metadata",
            source_group=req.photo_id,
            verdict="unverifiable",
            risk_direction="neutral",
            confidence=0.55,
            summary=risk_clues[0] + "。",
            details=details,
            status="ok",
        )

    return EvidenceNode(
        node_id="E2_exif",
        evidence_type="exif_metadata",
        source_group=req.photo_id,
        verdict="normal",
        risk_direction="support_claim",
        confidence=0.80,
        summary="EXIF 元数据完整，拍摄时间与报案时间基本一致，未检出修图软件字段。",
        details=details,
        status="ok",
    )
