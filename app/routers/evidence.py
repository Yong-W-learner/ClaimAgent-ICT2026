import base64
import sqlite3
from typing import Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.schemas import CrossCaseRequest, EvidenceNode, HistoryImageRequest, ImageCheckRequest
from app.services.evidence_service import (
    check_cross_case_retrieval,
    check_exif_metadata,
    check_image_forgery,
    check_vehicle_damage,
)

router = APIRouter(prefix="/api/v1/evidence", tags=["Evidence Verification (成员B)"])


@router.post("/forgery", response_model=EvidenceNode, summary="E1 图像真伪与AIGC篡改检测")
def api_check_forgery(req: ImageCheckRequest) -> EvidenceNode:
    return check_image_forgery(req)


@router.post("/exif", response_model=EvidenceNode, summary="E2 EXIF 元数据提取与时空校验")
def api_check_exif(req: ImageCheckRequest) -> EvidenceNode:
    return check_exif_metadata(req)


@router.post("/cross-case", response_model=EvidenceNode, summary="E3 跨案图库指纹与向量检索")
def api_check_cross_case(req: CrossCaseRequest) -> EvidenceNode:
    return check_cross_case_retrieval(req)


@router.post("/damage", response_model=EvidenceNode, summary="E5 YOLOv8 车辆损伤检测")
def api_check_damage(req: ImageCheckRequest) -> EvidenceNode:
    return check_vehicle_damage(req)


@router.post("/history-image", summary="入库历史原图及案件信息，生成指纹和向量")
def api_add_history_image(req: HistoryImageRequest):
    from app.services.cross_case import ImageIndex
    from app.services.evidence_service import _load_image_bytes

    try:
        return ImageIndex().add(req, _load_image_bytes(req.image_base64))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RuntimeError, OSError, sqlite3.Error) as exc:
        raise HTTPException(status_code=503, detail="历史图片索引服务不可用，请检查模型和持久化存储") from exc


@router.post("/inspect-upload", summary="【调试专用】上传单张本地照片一键跑完 E1+E2+E3+E5")
async def api_inspect_upload(
    file: UploadFile = File(..., description="本地事故照片"),
    claim_id: str = Form(default="CLM-LOCAL-001"),
    reported_time: Optional[str] = Form(default="2026-11-29 10:00:00"),
    accident_time: Optional[str] = Form(default="2026-11-29T10:00:00+08:00"),
    plate_number: Optional[str] = Form(default="渝A88X21"),
) -> Dict[str, EvidenceNode]:
    raw = await file.read()
    b64 = base64.b64encode(raw).decode("utf-8")
    req = CrossCaseRequest(
        claim_id=claim_id,
        photo_id=file.filename or "img_01",
        image_base64=b64,
        reported_time=reported_time,
        accident_time=accident_time,
        plate_number=plate_number,
    )
    return {
        "E1_forgery": check_image_forgery(req),
        "E2_exif": check_exif_metadata(req),
        "E3_cross_case": check_cross_case_retrieval(req),
        "E5_damage": check_vehicle_damage(req),
    }
