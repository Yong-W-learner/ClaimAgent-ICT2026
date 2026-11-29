"""SIGMA 关系判断回归：同一事实才能建立支持或冲突关系。"""
import unittest

from app.schemas import EvidenceNode, SigmaRequest
from app.services.sigma_engine import _infer_pair_relation, run_sigma_reasoning


def node(name, direction="support_claim", assertions=None, **kwargs):
    return EvidenceNode(
        node_id=name, evidence_type=name, source_group="img_01",
        verdict=kwargs.pop("verdict", "normal"), risk_direction=direction,
        confidence=0.9, summary=name,
        details={"assertions": assertions or []}, **kwargs,
    )


def fact(value, subject="photo:img_01", predicate="capture_date"):
    return {"subject": subject, "predicate": predicate, "value": value}


class RelationTests(unittest.TestCase):
    def test_labels_alone_do_not_create_edges(self):
        for direction in ("fraud_risk", "support_claim"):
            a, b = node("A"), node("B", direction)
            self.assertEqual(_infer_pair_relation(a, b)[0], 0)

    def test_same_fact_supports_even_with_different_risk_labels(self):
        a = node("A", assertions=[fact("2026-11-20")])
        b = node("B", "fraud_risk", assertions=[fact("2026-11-20")])
        self.assertEqual(_infer_pair_relation(a, b)[0], 1)
        self.assertEqual(_infer_pair_relation(b, a)[0], 1)

    def test_opposite_fact_creates_real_conflict(self):
        a = node("A", assertions=[fact("2026-11-20")])
        b = node("B", assertions=[fact("2026-10-01")])
        self.assertEqual(_infer_pair_relation(a, b)[0], -1)
        result = run_sigma_reasoning(SigmaRequest(claim_id="test", evidences=[a, b]))
        self.assertEqual(result.conflict_ratio, 1.0)
        self.assertEqual(result.consensus_level, "high_conflict")
        self.assertEqual(len(result.conflict_explanations), 1)

    def test_different_subject_or_predicate_is_neutral(self):
        a = node("A", assertions=[fact("today")])
        for f in (fact("old", subject="photo:img_02"), fact("old", predicate="watermark_date")):
            self.assertEqual(_infer_pair_relation(a, node("B", assertions=[f]))[0], 0)

    def test_missing_or_unverifiable_evidence_is_neutral(self):
        a = node("A", assertions=[fact("today")])
        for options in ({"status": "tool_error"}, {"verdict": "unverifiable"}):
            b = node("B", assertions=[fact("old")], **options)
            self.assertEqual(_infer_pair_relation(a, b)[0], 0)

    def test_mixed_and_malformed_facts_do_not_force_an_edge(self):
        a = node("A", assertions=[fact("today"), fact("red", predicate="color")])
        b = node("B", assertions=[fact("old"), fact("red", predicate="color")])
        self.assertEqual(_infer_pair_relation(a, b)[0], 0)
        b.details["assertions"] = [None, {}, fact("old"), fact("today")]
        self.assertEqual(_infer_pair_relation(a, b)[0], 0)

    def test_no_comparable_facts_means_no_consensus(self):
        result = run_sigma_reasoning(SigmaRequest(claim_id="test", evidences=[node("A"), node("B")]))
        self.assertEqual(result.graph.edges, [])
        self.assertIsNone(result.conflict_ratio)
        self.assertEqual(result.consensus_level, "unverifiable")

    def test_old_photo_dates_must_match_and_refer_to_same_photo(self):
        a, b = node("A", "fraud_risk", verdict="suspicious"), node("B", "fraud_risk", verdict="suspicious")
        a.evidence_type = "exif_metadata"
        b.evidence_type = "cross_case_retrieval"
        a.details = {"exif_time": "2025-09-12 16:18:05", "reported_time": "2026-11-20"}
        b.details = {"matched_case_id": "old", "matched_date": "2025-09-12"}
        self.assertEqual(_infer_pair_relation(a, b)[0], 1)
        b.source_group = "img_02"
        self.assertEqual(_infer_pair_relation(a, b)[0], 0)
        b.source_group = "img_01"
        b.details["matched_date"] = "2025-09-13"
        self.assertEqual(_infer_pair_relation(a, b)[0], 0)
        del b.details["matched_date"]
        self.assertEqual(_infer_pair_relation(a, b)[0], 0)


if __name__ == "__main__":
    unittest.main()
