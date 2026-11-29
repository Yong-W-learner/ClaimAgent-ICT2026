from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from app.schemas import (
    FraudScoreRequest,
    FraudScoreResponse,
    QualityCheckRequest,
    QualityCheckResponse,
    QuoteLineItem,
    QuoteRequest,
    QuoteResponse,
)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CATALOG_PATH = DATA_DIR / "parts_price_catalog.json"

FORBIDDEN_COMPLIANCE_PHRASES = [
    "直接拒赔",
    "拒绝赔付",
    "承诺赔付",
    "保证打款",
    "立即自动打款",
]


def _load_catalog() -> Dict:
    with CATALOG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def calculate_quote(req: QuoteRequest) -> QuoteResponse:
    """确定性定损报价：严格查配件工时库并按 单价*数量+工时费 汇总，杜绝大模型算术幻觉。"""
    catalog = _load_catalog()
    multiplier = catalog["tier_multipliers"].get(req.vehicle_tier, 1.0)
    parts_db = catalog["parts"]
    version = catalog.get("catalog_version", "SIM-V1")

    items: List[QuoteLineItem] = []
    manual_items: List[str] = []
    total = 0.0

    for dmg in req.damages:
        part_info = parts_db.get(dmg.part_code)
        if not part_info or dmg.severity not in part_info:
            manual_items.append(f"{dmg.part_code}({dmg.severity})")
            items.append(
                QuoteLineItem(
                    part_code=dmg.part_code,
                    part_name=dmg.part_code,
                    action="待人工拆检核价",
                    unit_price=0.0,
                    quantity=dmg.quantity,
                    labor_fee=0.0,
                    subtotal=0.0,
                    price_source="NOT_FOUND",
                    needs_manual_pricing=True,
                )
            )
            continue

        spec = part_info[dmg.severity]
        unit_price = round(spec["unit_price"] * multiplier, 2)
        labor_fee = round(spec["labor_fee"] * multiplier, 2)
        subtotal = round(unit_price * dmg.quantity + labor_fee, 2)
        total = round(total + subtotal, 2)

        items.append(
            QuoteLineItem(
                part_code=dmg.part_code,
                part_name=part_info["name"],
                action=spec["action"],
                unit_price=unit_price,
                quantity=dmg.quantity,
                labor_fee=labor_fee,
                subtotal=subtotal,
                price_source=f"{version}:{dmg.part_code}:{dmg.severity}",
                needs_manual_pricing=(dmg.part_code == "roof" and dmg.severity == "severe"),
            )
        )

    if req.has_evidence_conflict:
        note = "【风险提示】当前案件存在显著证据冲突，本维修估算仅作为人工核损参考，不作为赔付依据。"
    elif manual_items:
        note = f"部分项目（{', '.join(manual_items)}）未命中标准价格库，需人工核价后确认最终金额。"
    else:
        note = "本报价由标准配件工时库确定性计算生成，最终赔付金额须结合保单条款与核损结果确定。"

    return QuoteResponse(
        claim_id=req.claim_id,
        vehicle_tier=req.vehicle_tier,
        items=items,
        total_amount=total,
        manual_pricing_items=manual_items,
        advisory_note=note,
    )


def evaluate_fraud_risk(req: FraudScoreRequest) -> FraudScoreResponse:
    """可解释加权反欺诈评分：与 SIGMA 结果解耦，避免同源线索重复计权。"""
    score = 0.0
    rules: List[str] = []

    sigma = req.sigma_result
    # 1. 来自 SIGMA 的宏观证据信号（统一计分，不再把单条图像线索二次加分）
    if sigma.overall_risk_signal == "high":
        score += 55.0
        rules.append("SIGMA 证据推理判定总体风险信号为高（+55）")
    elif sigma.overall_risk_signal == "medium":
        score += 30.0
        rules.append("SIGMA 证据推理判定总体风险信号为中（+30）")

    if sigma.consensus_level == "high_conflict":
        score += 15.0
        rules.append(f"SIGMA 证据分歧度高 conflict_ratio={sigma.conflict_ratio}（+15）")

    # 2. 业务与历史维度补充信号
    if req.history_claim_count_12m >= 3:
        score += 15.0
        rules.append(f"近12个月历史理赔频次偏高：{req.history_claim_count_12m}次（+15）")
    if req.suspected_old_damage:
        score += 15.0
        rules.append("存在疑似旧伤新赔业务特征（+15）")
    if req.duplicate_claim_flag:
        score += 20.0
        rules.append("命中历史重复索赔记录（+20）")
    if req.quote_total > 5000.0:
        score += 10.0
        rules.append(f"单案估算金额超过 5000 元阈值：{req.quote_total:.2f}元（+10）")

    score = min(100.0, round(score, 2))

    if score >= 65.0:
        risk_level = "high"
    elif score >= 30.0:
        risk_level = "medium"
    else:
        risk_level = "low"

    # 路由决策：缺关键材料或高分歧时，即使风险分不高也不允许自动流转
    if req.missing_key_evidence:
        route = "request_supplement"
        rules.append("缺少关键核验材料，强制先进入补件流程")
    elif risk_level == "high":
        route = "fraud_investigation"
    elif risk_level == "medium" or sigma.consensus_level in ("high_conflict", "unverifiable") or req.quote_total > 5000.0:
        route = "manual_review"
    else:
        route = "standard_fast_track"

    return FraudScoreResponse(
        claim_id=req.claim_id,
        risk_score=score,
        risk_level=risk_level,  # type: ignore[arg-type]
        triggered_rules=rules or ["未触发高风险规则，证据链一致且无异常信号"],
        recommended_route=route,  # type: ignore[arg-type]
        compliance_notice="本评分仅作为核损初审分流建议，严禁仅凭风险分直接拒赔或承诺自动赔付。",
    )


def run_quality_check(req: QualityCheckRequest) -> QualityCheckResponse:
    """确定性报告质控节点（防幻觉护城河）：核对价格溯源、算术加总、条款召回真实性、合规措辞。"""
    issues: List[str] = []
    manual_todos: List[str] = []

    # 1. 算术加总校验
    recomputed_total = round(sum(round(i.unit_price * i.quantity + i.labor_fee, 2) for i in req.quote.items), 2)
    math_ok = abs(recomputed_total - req.quote.total_amount) < 1e-2
    if not math_ok:
        issues.append(f"定损总额验算不一致：报告={req.quote.total_amount}，重算={recomputed_total}")
        manual_todos.append("核对定损明细与总价加总")

    # 2. 价格库溯源校验
    price_trace_ok = all(i.price_source != "NOT_FOUND" and not i.needs_manual_pricing for i in req.quote.items)
    if not price_trace_ok:
        issues.append("存在未命中标准价格库或需人工拆检核价的维修项目")
        manual_todos.append("人工核定缺失或大修项目配件价格")

    # 3. 条款引用防幻觉校验（报告引用的条款编号必须 100% 属于本次知识库召回集合）
    recalled_set = set(req.recalled_clause_ids)
    invalid_clauses = [c for c in req.cited_clause_ids if c not in recalled_set]
    clause_ok = len(invalid_clauses) == 0
    if not clause_ok:
        issues.append(f"检测到未在知识库召回结果中出现的条款引用（疑似幻觉）：{invalid_clauses}")
        manual_todos.append(f"人工复核条款引用真实性：{invalid_clauses}")

    # 4. 损伤与照片对应性校验
    photo_map_ok = all(i.part_code in req.damage_photo_mapping for i in req.quote.items)
    if not photo_map_ok:
        missing_parts = [i.part_code for i in req.quote.items if i.part_code not in req.damage_photo_mapping]
        issues.append(f"以下受损部件缺少对应照片溯源：{missing_parts}")
        manual_todos.append(f"补充确认部件照片来源：{missing_parts}")

    # 5. 合规措辞校验
    hit_forbidden = [p for p in FORBIDDEN_COMPLIANCE_PHRASES if p in req.report_text]
    compliance_ok = len(hit_forbidden) == 0
    if not compliance_ok:
        issues.append(f"报告包含不合规自动裁决措辞：{hit_forbidden}")
        manual_todos.append("修正报告措辞为“建议”性质")

    checks = {
        "math_consistency": math_ok,
        "price_traceability": price_trace_ok,
        "clause_grounding": clause_ok,
        "damage_photo_mapping": photo_map_ok,
        "compliance_wording": compliance_ok,
    }
    passed = all(checks.values())

    final_route = req.fraud_result.recommended_route
    if not passed and final_route == "standard_fast_track":
        final_route = "manual_review"
        manual_todos.append("因质控未全部通过，已自动降级为人工复核")

    return QualityCheckResponse(
        claim_id=req.claim_id,
        passed=passed,
        checks=checks,
        issues=issues,
        final_route=final_route,  # type: ignore[arg-type]
        manual_todos=manual_todos,
    )
