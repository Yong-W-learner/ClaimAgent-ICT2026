"""
端到端核心场景验证测试（不依赖网络，直接验证 3 大核心演示场景 + 防幻觉质控）：
1. 正常小额剐蹭 -> 低风险、强共识、质控通过 -> standard_fast_track
2. 历史照片跨案复用（EXIF早于报案 + 命中历史图，内容一致不构成反驳）-> 高风险、输出旧图支持边 -> fraud_investigation
3. 缺少关键角度照片 + 报告编造条款幻觉 -> 强制补件与质控拦截
"""

from app.schemas import (
    DamageItemInput,
    EvidenceNode,
    FraudScoreRequest,
    ImageCheckRequest,
    QualityCheckRequest,
    QuoteRequest,
    SigmaRequest,
)
from app.services.evidence_service import (
    check_cross_case_retrieval,
    check_exif_metadata,
    check_image_forgery,
    check_vehicle_damage,
)
from app.services.pricing_and_qc import (
    calculate_quote,
    evaluate_fraud_risk,
    run_quality_check,
)
from app.services.sigma_engine import run_sigma_reasoning


def test_scenario_1_normal_scratch():
    req = ImageCheckRequest(claim_id="CLM-TEST-001", photo_id="img_01", mock_scenario="normal_scratch")
    evidences = [
        check_image_forgery(req),
        check_exif_metadata(req),
        check_cross_case_retrieval(req),
        EvidenceNode(
            node_id="E4_consistency",
            evidence_type="text_image_consistency",
            source_group="img_01",
            verdict="normal",
            risk_direction="support_claim",
            confidence=0.88,
            summary="报案描述左前剐蹭与照片受损位置一致，车牌与保单相符。",
            status="ok",
        ),
        check_vehicle_damage(req),
    ]
    for ev in evidences:
        if ev.node_id in ("E4_consistency", "E5_damage"):
            ev.details["assertions"] = [
                {"subject": "photo:img_01/front_bumper", "predicate": "visible_damage", "value": "scratch"}
            ]
    sigma = run_sigma_reasoning(SigmaRequest(claim_id="CLM-TEST-001", evidences=evidences))
    assert sigma.consensus_level == "strong_consensus"
    assert sigma.overall_risk_signal == "low"
    assert sigma.conflict_ratio == 0.0

    quote = calculate_quote(
        QuoteRequest(
            claim_id="CLM-TEST-001",
            vehicle_tier="midrange",
            damages=[DamageItemInput(part_code="front_bumper", severity="minor")],
            has_evidence_conflict=False,
        )
    )
    assert quote.total_amount == 480.0

    fraud = evaluate_fraud_risk(FraudScoreRequest(claim_id="CLM-TEST-001", sigma_result=sigma, quote_total=quote.total_amount))
    assert fraud.risk_level == "low"
    assert fraud.recommended_route == "standard_fast_track"

    qc = run_quality_check(
        QualityCheckRequest(
            claim_id="CLM-TEST-001",
            quote=quote,
            fraud_result=fraud,
            recalled_clause_ids=["条款-1.1", "条款-2.3"],
            cited_clause_ids=["条款-1.1", "条款-2.3"],
            damage_photo_mapping={"front_bumper": "img_01"},
            report_text="建议进入常规极速理赔通道，依据条款-1.1与条款-2.3给出维修参考金额。",
        )
    )
    assert qc.passed is True
    assert qc.final_route == "standard_fast_track"


def test_scenario_2_reused_photo_conflict():
    req = ImageCheckRequest(claim_id="CLM-TEST-002", photo_id="img_01", mock_scenario="reused_photo")
    evidences = [
        check_image_forgery(req),       # normal (无 AI 痕迹，与跨案复用解耦不建冲突边)
        check_exif_metadata(req),       # fraud_risk
        check_cross_case_retrieval(req),# fraud_risk (与 EXIF 形成 +1 支持边)
        EvidenceNode(
            node_id="E4_consistency",
            evidence_type="text_image_consistency",
            source_group="img_01",
            verdict="normal",
            risk_direction="support_claim",
            confidence=0.80,
            summary="单看照片内容与报案描述的左前碰撞位置一致。",
            status="ok",
        ),
        check_vehicle_damage(req),
    ]
    sigma = run_sigma_reasoning(SigmaRequest(claim_id="CLM-TEST-002", evidences=evidences))
    assert sigma.overall_risk_signal == "high"
    assert sigma.conflict_ratio == 0.0
    assert sigma.conflict_explanations == []
    assert sigma.consensus_level == "strong_consensus"
    assert len(sigma.graph.edges) > 0

    fraud = evaluate_fraud_risk(
        FraudScoreRequest(
            claim_id="CLM-TEST-002",
            sigma_result=sigma,
            quote_total=1500.0,
            duplicate_claim_flag=True,
        )
    )
    assert fraud.risk_level == "high"
    assert fraud.recommended_route == "fraud_investigation"


def test_scenario_3_missing_angle_and_hallucination_qc():
    req = ImageCheckRequest(claim_id="CLM-TEST-003", photo_id="img_01", mock_scenario="missing_angle")
    e5 = check_vehicle_damage(req)
    assert e5.status == "missing_input"

    sigma = run_sigma_reasoning(SigmaRequest(claim_id="CLM-TEST-003", evidences=[e5]))
    assert sigma.consensus_level == "unverifiable"

    quote = calculate_quote(
        QuoteRequest(
            claim_id="CLM-TEST-003",
            vehicle_tier="midrange",
            damages=[DamageItemInput(part_code="front_bumper", severity="minor")],
        )
    )
    fraud = evaluate_fraud_risk(
        FraudScoreRequest(
            claim_id="CLM-TEST-003",
            sigma_result=sigma,
            quote_total=quote.total_amount,
            missing_key_evidence=True,
        )
    )
    assert fraud.recommended_route == "request_supplement"

    # 模拟大模型编造了未召回的 "条款-9.9" 且使用了禁止的“直接拒赔”措辞
    qc = run_quality_check(
        QualityCheckRequest(
            claim_id="CLM-TEST-003",
            quote=quote,
            fraud_result=fraud,
            recalled_clause_ids=["条款-3.1"],
            cited_clause_ids=["条款-3.1", "条款-9.9"],
            damage_photo_mapping={"front_bumper": "img_01"},
            report_text="因材料缺失，系统决定直接拒赔。",
        )
    )
    assert qc.passed is False
    assert qc.checks["clause_grounding"] is False
    assert qc.checks["compliance_wording"] is False


if __name__ == "__main__":
    test_scenario_1_normal_scratch()
    test_scenario_2_reused_photo_conflict()
    test_scenario_3_missing_angle_and_hallucination_qc()
    print("ALL 3 END-TO-END SCENARIOS PASSED!")
