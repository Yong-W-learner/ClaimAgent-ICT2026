r"""
成员 B/C 一键评测跑分脚本（兼容合并后的满血版后端：E1 ELA + E2 EXIF/GPS + E3 MobileNetV2 SQLite + E5 YOLOv8 + SIGMA）：
运行方式：
    cd d:\HuaWei\ICT2026\claim_agent
    .\.venv\Scripts\python.exe -m scripts.run_eval_benchmark
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Dict, List

from app.schemas import CrossCaseRequest, FraudScoreRequest, SigmaRequest
from app.services.evidence_service import (
    check_cross_case_retrieval,
    check_exif_metadata,
    check_image_forgery,
    check_vehicle_damage,
)
from app.services.pricing_and_qc import evaluate_fraud_risk
from app.services.sigma_engine import run_sigma_reasoning
from app.services.vision.image_io import PROJECT_ROOT

EVAL_JSON_PATH = PROJECT_ROOT / "data" / "eval_dataset.json"
REPORT_PATH = PROJECT_ROOT / "data" / "eval_report.json"


def run_benchmark() -> None:
    if not EVAL_JSON_PATH.exists():
        print(f"[提示] 未找到 {EVAL_JSON_PATH}，请先运行 python -m scripts.build_eval_dataset")
        return

    cases: List[Dict] = json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8"))
    results: List[Dict] = []
    latencies: List[float] = []

    fraud_total = fraud_hit = 0
    normal_total = normal_false_alarm = 0
    blur_total = blur_caught = 0

    for c in cases:
        t0 = time.perf_counter()
        raw = Path(c["image_path"]).read_bytes()
        b64 = base64.b64encode(raw).decode("utf-8")
        iso_time = c["reported_time"].replace(" ", "T") + "+08:00"

        req = CrossCaseRequest(
            claim_id=c["claim_id"],
            photo_id="img_01",
            image_path=c["image_path"],
            image_base64=b64,
            reported_time=c["reported_time"],
            accident_time=iso_time,
            capture_timezone="+08:00",
            plate_number=c["plate_number"],
            accident_desc=c["accident_desc"],
        )
        e1 = check_image_forgery(req)
        e2 = check_exif_metadata(req)
        e3 = check_cross_case_retrieval(req)
        e5 = check_vehicle_damage(req)

        sigma = run_sigma_reasoning(SigmaRequest(claim_id=c["claim_id"], evidences=[e1, e2, e3, e5]))
        missing_key = e5.status == "missing_input" or (e1.status == "unverifiable" and e2.status == "unverifiable")
        fraud = evaluate_fraud_risk(
            FraudScoreRequest(
                claim_id=c["claim_id"],
                sigma_result=sigma,
                quote_total=800.0,
                missing_key_evidence=missing_key,
            )
        )
        elapsed = round(time.perf_counter() - t0, 3)
        latencies.append(elapsed)

        exp_risk = c["expected_risk"]
        if exp_risk == "high":
            fraud_total += 1
            if fraud.risk_level in ("medium", "high") or sigma.overall_risk_signal in ("medium", "high"):
                fraud_hit += 1
        elif exp_risk == "low":
            normal_total += 1
            if fraud.risk_level == "high":
                normal_false_alarm += 1
        elif exp_risk == "unverifiable":
            blur_total += 1
            if fraud.recommended_route == "request_supplement":
                blur_caught += 1

        results.append(
            {
                "claim_id": c["claim_id"],
                "scenario": c["scenario"],
                "expected_risk": exp_risk,
                "pred_sigma_risk": sigma.overall_risk_signal,
                "pred_fraud_level": fraud.risk_level,
                "pred_route": fraud.recommended_route,
                "conflict_ratio": sigma.conflict_ratio,
                "latency_sec": elapsed,
            }
        )

    summary = {
        "total_cases": len(cases),
        "fraud_recall": round(fraud_hit / fraud_total, 4) if fraud_total else None,
        "fraud_hit_detail": f"{fraud_hit}/{fraud_total}",
        "normal_false_alarm_rate": round(normal_false_alarm / normal_total, 4) if normal_total else None,
        "blur_supplement_rate": round(blur_caught / blur_total, 4) if blur_total else None,
        "avg_latency_sec": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "details": results,
    }
    REPORT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("========== 智赔 ClaimAgent 评测汇总 ==========")
    print(f"总评测用例数         : {summary['total_cases']}")
    print(f"欺诈线索召回率       : {summary['fraud_recall']*100:.1f}% ({summary['fraud_hit_detail']})" if summary['fraud_recall'] is not None else "欺诈召回率: N/A")
    print(f"正常件高危误杀率     : {summary['normal_false_alarm_rate']*100:.1f}%" if summary['normal_false_alarm_rate'] is not None else "正常件误杀率: N/A")
    print(f"低质模糊图补件拦截率 : {summary['blur_supplement_rate']*100:.1f}%" if summary['blur_supplement_rate'] is not None else "低质拦截率: N/A")
    print(f"单案平均核验耗时     : {summary['avg_latency_sec']} 秒")
    print(f"完整报告已保存至     : {REPORT_PATH}")


if __name__ == "__main__":
    run_benchmark()
