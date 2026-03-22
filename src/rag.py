"""Lightweight retrieval and reporting for chronic-disease SurvAgent."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class CaseReport:
    patient_id: str
    genomic_report: str
    clinical_report: str
    survival_time: float
    event_status: int
    metadata: Dict


class RAGSystem:
    """CPU-friendly case retrieval using TF-IDF similarity."""

    def __init__(self, database_path: str = "case_database.json"):
        self.database_path = database_path
        self.case_reports: List[CaseReport] = []
        self._load_database()

    def clear(self) -> None:
        self.case_reports = []
        self._save_to_disk()

    def _load_database(self) -> None:
        if not os.path.exists(self.database_path):
            return
        with open(self.database_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        self.case_reports = [CaseReport(**item) for item in data]

    def _save_to_disk(self) -> None:
        serializable = [asdict(case) for case in self.case_reports]
        with open(self.database_path, "w", encoding="utf-8") as file:
            json.dump(serializable, file, ensure_ascii=False, indent=2)

    def add_case(self, case: CaseReport) -> None:
        self.case_reports.append(case)
        self._save_to_disk()

    def _build_case_text(self, case_like: Dict) -> str:
        metadata = case_like.get("metadata", {})
        disease_group = metadata.get("disease_group", case_like.get("disease_group", "跨病种"))
        return (
            f"疾病分组 {disease_group} "
            f"基因组报告 {case_like.get('genomic_report', '')} "
            f"临床表型 {case_like.get('clinical_report', '')} "
            f"年龄 {metadata.get('age', 'Unknown')} 性别 {metadata.get('gender', 'Unknown')}"
        )

    def retrieve_similar_cases(
        self,
        query_case: Dict,
        k: int = 3,
        strategy: str = "combined",
    ) -> List[Dict]:
        del strategy
        if not self.case_reports:
            return []

        query_text = self._build_case_text(query_case)
        case_texts = [self._build_case_text(asdict(case)) for case in self.case_reports]
        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform([query_text] + case_texts)
        similarities = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

        ranked: List[Dict] = []
        for similarity, case in sorted(
            zip(similarities, self.case_reports),
            key=lambda item: item[0],
            reverse=True,
        ):
            if case.patient_id == query_case.get("patient_id"):
                continue
            metadata_similarity = self._calculate_metadata_similarity(query_case.get("metadata", {}), case.metadata)
            combined_similarity = float(0.8 * similarity + 0.2 * metadata_similarity)
            ranked.append(
                {
                    "patient_id": case.patient_id,
                    "genomic_report": case.genomic_report,
                    "clinical_report": case.clinical_report,
                    "survival_time": case.survival_time,
                    "event_status": case.event_status,
                    "metadata": case.metadata,
                    "similarity": combined_similarity,
                }
            )
        return ranked[:k]

    def analyze_case_similarity(self, case1: Dict, case2: Dict) -> Dict[str, float]:
        vectorizer = TfidfVectorizer()
        text1 = self._build_case_text(case1)
        text2 = self._build_case_text(case2)
        matrix = vectorizer.fit_transform([text1, text2])
        text_similarity = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
        metadata_similarity = self._calculate_metadata_similarity(case1.get("metadata", {}), case2.get("metadata", {}))
        return {
            "genomic_clinical_similarity": text_similarity,
            "metadata_similarity": metadata_similarity,
            "combined_similarity": float(0.8 * text_similarity + 0.2 * metadata_similarity),
        }

    def _calculate_metadata_similarity(self, metadata1: Dict, metadata2: Dict) -> float:
        similarity = 0.0
        count = 0
        for field in ("gender", "disease_group"):
            if metadata1.get(field) is not None and metadata2.get(field) is not None:
                similarity += 1.0 if metadata1[field] == metadata2[field] else 0.0
                count += 1

        if metadata1.get("age") is not None and metadata2.get("age") is not None:
            age_gap = abs(float(metadata1["age"]) - float(metadata2["age"]))
            similarity += max(0.0, 1.0 - age_gap / 30.0)
            count += 1

        return similarity / count if count else 0.0


class ReportGenerator:
    """Structured report generator for genomic + clinical phenotype cases."""

    def generate_multimodal_report(self, case: Dict) -> str:
        return f"""
慢性病多模态病例分析报告
====================
患者ID: {case['patient_id']}
生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

【基因组分析】
{case['genomic_report']}

【临床表型分析】
{case['clinical_report']}

【综合评估】
- 基因模块摘要：{self._summarize_genomic_features(case['genomic_report'])}
- 临床风险摘要：{self._summarize_clinical_features(case['clinical_report'])}
- 模态一致性：{self._assess_consistency(case)}

【风险分层】
- 基因层风险：{self._assess_genomic_risk(case['genomic_report'])}
- 临床层风险：{self._assess_clinical_risk(case['clinical_report'])}
- 综合风险：{self._assess_combined_risk(case)}

【学习建议】
- {self._generate_recommendations(case)}
""".strip()

    def _summarize_genomic_features(self, genomic_report: str) -> str:
        summary_terms = [
            ("炎症", "炎症相关模块活跃"),
            ("代谢", "代谢调控信号异常"),
            ("纤维化", "组织重塑/纤维化信号增强"),
            ("内皮", "血管内皮功能受损"),
        ]
        matches = [label for term, label in summary_terms if term in genomic_report]
        return "；".join(matches) if matches else "未见明显高风险遗传模块"

    def _summarize_clinical_features(self, clinical_report: str) -> str:
        indicators = [
            ("高血压", "血压控制不佳"),
            ("HbA1c", "糖代谢负担较高"),
            ("eGFR", "肾功能下降"),
            ("CRP", "炎症水平升高"),
            ("吸烟", "生活方式风险存在"),
        ]
        matches = [label for term, label in indicators if term in clinical_report]
        return "；".join(matches) if matches else "临床表型整体平稳"

    def _assess_consistency(self, case: Dict) -> str:
        genomic_high_risk = self._assess_genomic_risk(case["genomic_report"]) in {"高风险", "中高风险"}
        clinical_high_risk = self._assess_clinical_risk(case["clinical_report"]) in {"高风险", "中高风险"}
        if genomic_high_risk and clinical_high_risk:
            return "基因与临床证据方向一致，均提示较高长期风险"
        if genomic_high_risk or clinical_high_risk:
            return "一类模态提示高风险，建议后续做敏感性分析"
        return "两类模态均未提示明显高风险"

    def _assess_genomic_risk(self, genomic_report: str) -> str:
        hits = sum(term in genomic_report for term in ["高突变率", "炎症", "纤维化", "代谢失衡", "内皮"])
        if hits >= 3:
            return "高风险"
        if hits == 2:
            return "中高风险"
        if hits == 1:
            return "中等风险"
        return "低风险"

    def _assess_clinical_risk(self, clinical_report: str) -> str:
        hits = sum(term in clinical_report for term in ["高血压", "HbA1c", "eGFR", "CRP", "吸烟", "共病"])
        if hits >= 4:
            return "高风险"
        if hits >= 2:
            return "中高风险"
        if hits == 1:
            return "中等风险"
        return "低风险"

    def _assess_combined_risk(self, case: Dict) -> str:
        genomic_risk = self._assess_genomic_risk(case["genomic_report"])
        clinical_risk = self._assess_clinical_risk(case["clinical_report"])
        if "高风险" in {genomic_risk, clinical_risk}:
            return "高风险"
        if "中高风险" in {genomic_risk, clinical_risk}:
            return "中高风险"
        if genomic_risk == "中等风险" or clinical_risk == "中等风险":
            return "中等风险"
        return "低风险"

    def _generate_recommendations(self, case: Dict) -> str:
        risk = self._assess_combined_risk(case)
        if risk == "高风险":
            return "优先关注高危表型、增强风险沟通，并在真实队列中验证该遗传-临床组合。"
        if risk == "中高风险":
            return "建议拆分单病种子队列，检查关键基因模块在不同表型层中的稳定性。"
        return "适合作为教学案例，用于理解低风险慢性病表型下的基因-临床整合流程。"


def main() -> None:
    print("Loaded chronic-disease RAG module")


if __name__ == "__main__":
    main()
