from __future__ import annotations

import math
from typing import Dict, List, Tuple

from app.schemas import (
    EvidenceNode,
    GraphEdge,
    GraphNode,
    RankedEvidence,
    SigmaGraph,
    SigmaRequest,
    SigmaResponse,
)

NODE_LABELS: Dict[str, str] = {
    "E1_forgery": "图像真伪鉴伪",
    "E2_exif": "EXIF元数据校验",
    "E3_cross_case": "跨案图库检索",
    "E4_consistency": "图文一致性核对",
    "E5_damage": "YOLOv8车损检测",
}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def _facts(node: EvidenceNode) -> Dict[Tuple[str, str], str]:
    """读取已核验的单值事实；同一键出现不同值时放弃该键。"""
    facts: Dict[Tuple[str, str], str] = {}
    ambiguous = set()
    raw = node.details.get("assertions", [])
    if not isinstance(raw, list):
        return facts
    for item in raw:
        if not isinstance(item, dict):
            continue
        subject, predicate, value = (item.get(k) for k in ("subject", "predicate", "value"))
        if not all(isinstance(v, str) and v.strip() for v in (subject, predicate, value)):
            continue
        key = (subject.strip(), predicate.strip())
        value = value.strip()
        if key in facts and facts[key] != value:
            ambiguous.add(key)
        facts[key] = value
    return {k: v for k, v in facts.items() if k not in ambiguous}


def _infer_pair_relation(a: EvidenceNode, b: EvidenceNode) -> Tuple[int, str]:
    """
    只比较同一对象、同一单值事实，不依据 risk_direction 推断关系。
    details.assertions: [{"subject": "photo:img_01", "predicate": "capture_date",
                          "value": "2026-11-20"}]
    predicate 必须表示单值属性；集合成员应拆为各自的单值属性。
    同时存在支持和冲突时，两节点无法用单条边表达，保守记为中立。
    """
    if a.status != "ok" or b.status != "ok" or a.verdict == "unverifiable" or b.verdict == "unverifiable":
        return 0, "存在未完成或无法核验节点"

    fa, fb = _facts(a), _facts(b)
    shared = fa.keys() & fb.keys()
    if shared:
        agreements = [k for k in shared if fa[k] == fb[k]]
        conflicts = [k for k in shared if fa[k] != fb[k]]
        if agreements and conflicts:
            return 0, "同时存在支持与冲突的事实，需要拆分证据后再建边"
        keys = sorted(conflicts or agreements)
        reason = "；".join(f"{subject}/{predicate}: {fa[(subject, predicate)]} vs {fb[(subject, predicate)]}"
                          for subject, predicate in keys)
        return (-1, "同一对象的单值事实不一致：" + reason) if conflicts else (1, "同一对象的事实一致：" + reason)

    # 兼容现有旧图演示数据：必须是同一照片，且历史日期与 EXIF
    # 日期吻合并早于报案日期，才互相印证。异常标签本身不够。
    by_type = {a.evidence_type: a, b.evidence_type: b}
    meta = by_type.get("exif_metadata")
    history = by_type.get("cross_case_retrieval")
    if meta and history and a.source_group == b.source_group and a.source_group != "default":
        if meta.verdict == "suspicious" and history.verdict == "suspicious" and history.details.get("matched_case_id"):
            from datetime import date
            try:
                captured = date.fromisoformat(str(meta.details["exif_time"])[:10])
                matched = date.fromisoformat(str(history.details["matched_date"])[:10])
                reported = date.fromisoformat(str(meta.details["reported_time"])[:10])
            except (KeyError, ValueError, TypeError):
                return 0, "缺少可比对的拍摄日期、历史日期或报案日期"
            if captured == matched and captured < reported:
                return 1, "同一照片的拍摄日期与历史案件日期吻合，且均早于本次报案，支持旧图复用疑点"

    return 0, "未提供同一对象、同一事实的可比对依据，风险方向相同或相反均不足以建边"


def run_sigma_reasoning(req: SigmaRequest) -> SigmaResponse:
    """
    SIGMA 证据冲突推理引擎：
    1. 建图 + 同源去重衰减（同一 source_group 且同一 evidence_type 的重复线索不重复计权）
    2. 同步阻尼消息传递迭代（默认 4 轮）
    3. 按 initial_conf * sigmoid(net_support) 排序，计算分歧度 conflict_ratio 与前端图谱结构
    """
    # Step 0: 同源重复线索去重（保留同 (source_group, evidence_type) 下置信度最高的一条）
    dedup_map: Dict[Tuple[str, str], EvidenceNode] = {}
    for ev in req.evidences:
        key = (ev.source_group, ev.evidence_type)
        if key not in dedup_map or ev.confidence > dedup_map[key].confidence:
            dedup_map[key] = ev
    nodes = list(dedup_map.values())

    # Step 1: 构建证据关系图
    edges: List[GraphEdge] = []
    adj: Dict[str, List[Tuple[str, int, float]]] = {n.node_id: [] for n in nodes}
    pos_weight_sum = 0.0
    neg_weight_sum = 0.0
    conflict_explanations: List[str] = []

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a, b = nodes[i], nodes[j]
            rel, reason = _infer_pair_relation(a, b)
            if rel == 0:
                continue
            weight = round(a.confidence * b.confidence, 4)
            edges.append(
                GraphEdge(
                    source=a.node_id,
                    target=b.node_id,
                    relation=rel,  # type: ignore[arg-type]
                    weight=weight,
                    reason=reason,
                )
            )
            adj[a.node_id].append((b.node_id, rel, weight))
            adj[b.node_id].append((a.node_id, rel, weight))
            if rel == 1:
                pos_weight_sum += weight
            else:
                neg_weight_sum += weight
                conflict_explanations.append(f"[冲突] {reason}（边权 {weight:.2f}）")

    # Step 2: 同步阻尼迭代传播
    scores: Dict[str, float] = {n.node_id: n.confidence for n in nodes}
    net_supports: Dict[str, float] = {n.node_id: 0.0 for n in nodes}

    for _ in range(req.iterations):
        next_scores: Dict[str, float] = {}
        for n in nodes:
            net = 0.0
            for nb_id, rel, w in adj[n.node_id]:
                net += rel * w * scores[nb_id]
            net_supports[n.node_id] = round(net, 4)
            updated = n.confidence + req.damping * net
            next_scores[n.node_id] = max(0.0, min(1.0, round(updated, 4)))
        scores = next_scores

    # Step 3: 排序与角色划分
    ranked: List[RankedEvidence] = []
    for n in nodes:
        net = net_supports[n.node_id]
        final_score = round(n.confidence * _sigmoid(net), 4)
        has_neg = any(rel == -1 for _, rel, _ in adj[n.node_id])
        if has_neg and net < 0:
            role = "disputed"
        elif final_score >= 0.45 and n.status == "ok":
            role = "primary"
        else:
            role = "weak"
        ranked.append(
            RankedEvidence(
                node_id=n.node_id,
                evidence_type=n.evidence_type,
                verdict=n.verdict,
                risk_direction=n.risk_direction,
                initial_conf=n.confidence,
                net_support=net,
                final_score=final_score,
                role=role,  # type: ignore[arg-type]
                summary=n.summary,
            )
        )
    ranked.sort(key=lambda x: x.final_score, reverse=True)

    # Step 4: 计算分歧度、共识等级与总体风险方向
    total_edge_weight = pos_weight_sum + neg_weight_sum
    if total_edge_weight <= 0.0:
        conflict_ratio = None
        consensus_level = "unverifiable"
    else:
        conflict_ratio = round(neg_weight_sum / total_edge_weight, 4)
        if conflict_ratio >= 0.30:
            consensus_level = "high_conflict"
        elif conflict_ratio >= 0.15:
            consensus_level = "moderate_consensus"
        else:
            consensus_level = "strong_consensus"

    fraud_mass = sum(r.final_score for r in ranked if r.risk_direction == "fraud_risk")
    support_mass = sum(r.final_score for r in ranked if r.risk_direction == "support_claim")
    if fraud_mass == 0.0 and support_mass == 0.0:
        overall_risk = "unverifiable"
    elif fraud_mass >= 0.65 or (fraud_mass > support_mass and fraud_mass >= 0.4):
        overall_risk = "high"
    elif fraud_mass > 0.0 or consensus_level == "high_conflict":
        overall_risk = "medium"
    else:
        overall_risk = "low"

    # 待核实项汇总
    pending: List[str] = []
    for n in nodes:
        if n.status != "ok" or n.verdict == "unverifiable":
            pending.append(f"[{NODE_LABELS.get(n.node_id, n.node_id)}] 状态={n.status}，建议补充核验：{n.summary}")
    if consensus_level == "high_conflict":
        pending.append(f"多源证据分歧度较高（conflict_ratio={conflict_ratio}），建议转人工复核冲突证据链。")

    graph = SigmaGraph(
        nodes=[
            GraphNode(
                id=r.node_id,
                label=NODE_LABELS.get(r.node_id, r.node_id),
                score=r.final_score,
                direction=r.risk_direction,
                verdict=r.verdict,
            )
            for r in ranked
        ],
        edges=edges,
    )

    return SigmaResponse(
        claim_id=req.claim_id,
        consensus_level=consensus_level,  # type: ignore[arg-type]
        conflict_ratio=conflict_ratio,
        overall_risk_signal=overall_risk,  # type: ignore[arg-type]
        ranked_evidences=ranked,
        graph=graph,
        conflict_explanations=conflict_explanations,
        pending_verifications=pending,
    )
