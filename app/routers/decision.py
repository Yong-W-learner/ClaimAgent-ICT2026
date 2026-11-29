from fastapi import APIRouter

from app.schemas import (
    FraudScoreRequest,
    FraudScoreResponse,
    QualityCheckRequest,
    QualityCheckResponse,
    QuoteRequest,
    QuoteResponse,
    SigmaRequest,
    SigmaResponse,
)
from app.services.pricing_and_qc import (
    calculate_quote,
    evaluate_fraud_risk,
    run_quality_check,
)
from app.services.sigma_engine import run_sigma_reasoning

router = APIRouter(prefix="/api/v1/decision", tags=["SIGMA & Risk Decision (成员C)"])


@router.post("/sigma", response_model=SigmaResponse, summary="SIGMA 多源证据冲突推理引擎")
def api_sigma_reasoning(req: SigmaRequest) -> SigmaResponse:
    return run_sigma_reasoning(req)


@router.post("/quote", response_model=QuoteResponse, summary="确定性定损报价计算")
def api_calculate_quote(req: QuoteRequest) -> QuoteResponse:
    return calculate_quote(req)


@router.post("/fraud-score", response_model=FraudScoreResponse, summary="可解释反欺诈评分与分流建议")
def api_fraud_score(req: FraudScoreRequest) -> FraudScoreResponse:
    return evaluate_fraud_risk(req)


@router.post("/quality-check", response_model=QualityCheckResponse, summary="确定性报告质控（防算术与条款幻觉）")
def api_quality_check(req: QualityCheckRequest) -> QualityCheckResponse:
    return run_quality_check(req)
