from __future__ import annotations

from datetime import date

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# ============================================================
# 1. 统一证据输出契约（成员 B 产出 -> 成员 A 接入 -> 成员 C 消费）
# ============================================================

VerdictType = Literal["normal", "suspicious", "inconsistent", "unverifiable"]
RiskDirectionType = Literal["support_claim", "fraud_risk", "neutral"]
StatusType = Literal["ok", "missing_input", "tool_error", "unverifiable"]


class EvidenceNode(BaseModel):
    node_id: str = Field(..., description="节点编号，如 E1_forgery / E2_exif / E3_cross_case / E4_consistency / E5_damage")
    evidence_type: str = Field(..., description="证据类型")
    source_group: str = Field(default="default", description="同源分组标识（如 img_01），用于 SIGMA 同源去重")
    verdict: VerdictType = Field(..., description="判断结论：normal / suspicious / inconsistent / unverifiable")
    risk_direction: RiskDirectionType = Field(..., description="风险指向：support_claim / fraud_risk / neutral")
    confidence: float = Field(..., ge=0.0, le=1.0, description="置信度 [0, 1]")
    summary: str = Field(..., description="一句话证据摘要")
    details: Dict[str, Any] = Field(default_factory=dict, description="证据明细（来源照片、比对字段、命中案件号等）")
    annotated_image_url: Optional[str] = Field(default=None, description="可选：带标注框的结果图片 URL")
    status: StatusType = Field(default="ok", description="节点执行状态：ok / missing_input / tool_error / unverifiable")


# ============================================================
# 2. 证据核验请求契约（供成员 A 在 AgentArts 中配置插件入参）
# ============================================================

class ImageCheckRequest(BaseModel):
    claim_id: str = Field(..., description="理赔案件编号")
    photo_id: str = Field(default="img_01", description="照片编号")
    image_path: Optional[str] = Field(default=None, description="服务器本地图片路径（演示/联调用）")
    image_base64: Optional[str] = Field(default=None, description="图片 Base64 字符串")
    reported_time: Optional[str] = Field(default=None, description="报案事故时间，如 2026-11-20 14:30:00")
    reported_location: Optional[str] = Field(default=None, description="报案事故地点")
    plate_number: Optional[str] = Field(default=None, description="报案车牌号")
    accident_desc: Optional[str] = Field(default=None, description="报案事故描述")
    mock_scenario: Optional[str] = Field(
        default=None,
        description="联调模拟场景：normal_scratch / reused_photo / ai_forged / missing_angle"
    
    )
    accident_latitude: Optional[float] = Field(default=None, ge=-90, le=90, allow_inf_nan=False, description="事故纬度")
    accident_longitude: Optional[float] = Field(default=None, ge=-180, le=180, allow_inf_nan=False, description="事故经度")
    accident_coordinate_system: Optional[Literal["WGS84", "GCJ02", "BD09"]] = Field(default=None, description="事故坐标系；第一版只比较 WGS84")
    location_tolerance_m: float = Field(default=500, gt=0, le=100000, allow_inf_nan=False, description="地点距离容忍范围，米；演示规则，非行业标准")
    accident_time: Optional[str] = Field(default=None,description="事故发生时间，带时区，例如 2026-11-28T14:00:00+08:00")
    capture_timezone: Optional[str] = Field(default=None,description="照片未记录时区时，补充提供的拍摄时区，例如 +08:00")


class CrossCaseRequest(ImageCheckRequest):
    incident_id: Optional[str] = Field(default=None, description="同一事故关联编号；用于区分不同案件下的同一事故材料")
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    phash_threshold: int = Field(default=6, ge=0, le=16, description="64位pHash距离阈值，演示配置")
    vector_threshold: float = Field(default=0.85, ge=-1, le=1, allow_inf_nan=False, description="视觉向量余弦召回阈值，非欺诈概率")


class HistoryImageRequest(BaseModel):
    image_id: str = Field(..., min_length=1, max_length=200)
    case_id: str = Field(..., min_length=1, max_length=200)
    incident_id: Optional[str] = None
    accident_date: date
    plate_number: Optional[str] = None
    image_base64: str = Field(..., min_length=1, description="历史原图Base64，不接受本地路径")



# ============================================================
# 3. SIGMA 证据冲突推理契约（成员 C 产出 -> 成员 A 渲染）
# ============================================================

class SigmaRequest(BaseModel):
    claim_id: str = Field(..., description="理赔案件编号")
    evidences: List[EvidenceNode] = Field(..., description="5 路并行证据节点输出列表")
    damping: float = Field(default=0.35, ge=0.05, le=0.8, description="阻尼系数")
    iterations: int = Field(default=4, ge=1, le=10, description="同步传播迭代轮数")


class RankedEvidence(BaseModel):
    node_id: str
    evidence_type: str
    verdict: VerdictType
    risk_direction: RiskDirectionType
    initial_conf: float
    net_support: float
    final_score: float
    role: Literal["primary", "disputed", "weak"]
    summary: str


class GraphNode(BaseModel):
    id: str
    label: str
    score: float
    direction: RiskDirectionType
    verdict: VerdictType


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: Literal[-1, 1]
    weight: float
    reason: str


class SigmaGraph(BaseModel):
    nodes: List[GraphNode]
    edges: List[GraphEdge]


class SigmaResponse(BaseModel):
    claim_id: str
    consensus_level: Literal["strong_consensus", "moderate_consensus", "high_conflict", "unverifiable"]
    conflict_ratio: Optional[float] = Field(None, description="负边权重占总边权比例；无有效边时为 None")
    overall_risk_signal: Literal["low", "medium", "high", "unverifiable"]
    ranked_evidences: List[RankedEvidence]
    graph: SigmaGraph
    conflict_explanations: List[str]
    pending_verifications: List[str]


# ============================================================
# 4. 定损报价、反欺诈评分、报告确定性质控契约
# ============================================================

class DamageItemInput(BaseModel):
    part_code: str = Field(..., description="部件编码，如 front_bumper / left_headlight / front_door")
    severity: Literal["minor", "moderate", "severe"] = Field(default="minor", description="损伤程度")
    quantity: int = Field(default=1, ge=1)


class QuoteRequest(BaseModel):
    claim_id: str
    vehicle_tier: Literal["economy", "midrange", "luxury"] = Field(default="midrange", description="车型档次")
    damages: List[DamageItemInput]
    has_evidence_conflict: bool = Field(default=False, description="是否存在显著证据冲突")


class QuoteLineItem(BaseModel):
    part_code: str
    part_name: str
    action: str
    unit_price: float
    quantity: int
    labor_fee: float
    subtotal: float
    price_source: str
    needs_manual_pricing: bool = False


class QuoteResponse(BaseModel):
    claim_id: str
    vehicle_tier: str
    items: List[QuoteLineItem]
    total_amount: float
    manual_pricing_items: List[str]
    advisory_note: str


class FraudScoreRequest(BaseModel):
    claim_id: str
    sigma_result: SigmaResponse
    quote_total: float = Field(default=0.0, ge=0.0)
    history_claim_count_12m: int = Field(default=0, ge=0, description="近12个月历史理赔次数")
    suspected_old_damage: bool = Field(default=False, description="是否疑似旧伤新赔")
    duplicate_claim_flag: bool = Field(default=False, description="是否命中重复索赔记录")
    missing_key_evidence: bool = Field(default=False, description="是否缺少关键核验材料")


class FraudScoreResponse(BaseModel):
    claim_id: str
    risk_score: float = Field(..., ge=0.0, le=100.0)
    risk_level: Literal["low", "medium", "high"]
    triggered_rules: List[str]
    recommended_route: Literal["standard_fast_track", "request_supplement", "manual_review", "fraud_investigation"]
    compliance_notice: str


class QualityCheckRequest(BaseModel):
    claim_id: str
    quote: QuoteResponse
    fraud_result: FraudScoreResponse
    recalled_clause_ids: List[str] = Field(default_factory=list, description="知识库本次真实召回的条款编号列表")
    cited_clause_ids: List[str] = Field(default_factory=list, description="生成报告中实际引用的条款编号列表")
    damage_photo_mapping: Dict[str, str] = Field(default_factory=dict, description="损伤部件到对应照片编号的映射")
    report_text: str = Field(default="", description="待质控的报告全文（用于合规措辞扫描）")


class QualityCheckResponse(BaseModel):
    claim_id: str
    passed: bool
    checks: Dict[str, bool]
    issues: List[str]
    final_route: Literal["standard_fast_track", "request_supplement", "manual_review", "fraud_investigation"]
    manual_todos: List[str]
