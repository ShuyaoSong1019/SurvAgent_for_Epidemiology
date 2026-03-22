"""Agent-style helpers for chronic-disease genomic interpretation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class GenomicReport:
    category: str
    prognostic_genes: List[str]
    statistics: Dict[str, float]
    gene_annotations: Dict[str, Dict]
    analysis_summary: str
    confidence_score: float
    survival_correlation: float


class GenAgent:
    """Rule-based genomic agent tuned for chronic-disease learning scenarios."""

    def __init__(
        self,
        gene_knowledge_base: Dict[str, Dict],
        model_name: str = "mock-llm",
        max_genes_per_category: int = 3,
    ):
        self.gene_knowledge_base = gene_knowledge_base
        self.model_name = model_name
        self.max_genes_per_category = max_genes_per_category

    def identify_prognostic_genes(self, features: Dict[str, Dict]) -> List[str]:
        prognostic_genes: List[str] = []
        for category_features in features.values():
            gene_scores = category_features.get("gene_scores", {})
            ranked_genes = sorted(gene_scores.items(), key=lambda item: item[1], reverse=True)
            selected = [gene for gene, _ in ranked_genes[: self.max_genes_per_category]]
            prognostic_genes.extend(selected)
        return sorted(set(prognostic_genes))

    def retrieve_raw_data(
        self,
        prognostic_genes: List[str],
        expression_data: pd.DataFrame,
    ) -> pd.DataFrame:
        available_genes = [gene for gene in prognostic_genes if gene in expression_data.index]
        if not available_genes:
            return expression_data.iloc[:0].copy()
        return expression_data.loc[available_genes]

    def query_gene_knowledge(self, prognostic_genes: List[str]) -> Dict[str, Dict]:
        gene_info: Dict[str, Dict] = {}
        for gene in prognostic_genes:
            gene_info[gene] = self.gene_knowledge_base.get(
                gene,
                {
                    "function": "Unknown",
                    "pathway": "Unknown",
                    "disease_association": "Unknown",
                    "evidence_sources": ["simulated"],
                },
            )
        return gene_info

    def generate_category_report(
        self,
        category: str,
        prognostic_genes: List[str],
        raw_expression: pd.DataFrame,
        gene_info: Dict[str, Dict],
        mutation_ratio: float,
        survival_months: Optional[float] = None,
    ) -> GenomicReport:
        statistics = self._calculate_statistics(raw_expression)
        survival_correlation = self._calculate_survival_correlation(raw_expression, survival_months)
        analysis_summary = self._generate_analysis_summary(
            category,
            prognostic_genes,
            statistics,
            gene_info,
            mutation_ratio,
            survival_correlation,
        )
        confidence_score = self._calculate_confidence_score(
            prognostic_genes,
            statistics,
            mutation_ratio,
            survival_correlation,
        )
        return GenomicReport(
            category=category,
            prognostic_genes=prognostic_genes,
            statistics=statistics,
            gene_annotations=gene_info,
            analysis_summary=analysis_summary,
            confidence_score=confidence_score,
            survival_correlation=survival_correlation,
        )

    def _calculate_statistics(self, expression_data: pd.DataFrame) -> Dict[str, float]:
        if expression_data.empty:
            return {"mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
        values = expression_data.values.astype(float)
        return {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    def _calculate_survival_correlation(
        self,
        expression_data: pd.DataFrame,
        survival_months: Optional[float],
    ) -> float:
        if expression_data.empty or survival_months is None:
            return 0.0
        average_signal = float(expression_data.mean(axis=1).mean())
        normalized_survival = (survival_months - 24.0) / 24.0
        return float(np.tanh(average_signal * 0.15 - normalized_survival * 0.5))

    def _generate_analysis_summary(
        self,
        category: str,
        prognostic_genes: List[str],
        statistics: Dict[str, float],
        gene_info: Dict[str, Dict],
        mutation_ratio: float,
        survival_correlation: float,
    ) -> str:
        lines = [
            f"[{category}] 共识别 {len(prognostic_genes)} 个候选预后基因：{', '.join(prognostic_genes) or '无'}。",
            f"该功能模块平均表达 {statistics['mean']:.2f}，标准差 {statistics['std']:.2f}，平均异常/CNV 比例 {mutation_ratio:.2f}。",
            f"该模块与预后方向的启发式相关度为 {survival_correlation:.2f}。",
        ]
        for gene in prognostic_genes:
            info = gene_info.get(gene, {})
            lines.append(
                f"- {gene}: {info.get('function', 'Unknown')}；关联方向：{info.get('disease_association', 'Unknown')}。"
            )
        return "\n".join(lines)

    def _calculate_confidence_score(
        self,
        prognostic_genes: List[str],
        statistics: Dict[str, float],
        mutation_ratio: float,
        survival_correlation: float,
    ) -> float:
        score = 0.2
        score += min(len(prognostic_genes), self.max_genes_per_category) * 0.15
        score += min(abs(statistics["mean"]) / 3.0, 0.2)
        score += min(mutation_ratio, 0.2)
        score += min(abs(survival_correlation) * 0.3, 0.25)
        return float(min(score, 0.95))

    def analyze_genomic_data(
        self,
        features: Dict[str, Dict],
        expression_data: pd.DataFrame,
        survival_months: Optional[float] = None,
    ) -> List[GenomicReport]:
        reports: List[GenomicReport] = []
        for category, category_features in features.items():
            prognostic_genes = self.identify_prognostic_genes({category: category_features})
            raw_expression = self.retrieve_raw_data(prognostic_genes, expression_data)
            gene_info = self.query_gene_knowledge(prognostic_genes)
            report = self.generate_category_report(
                category=category,
                prognostic_genes=prognostic_genes,
                raw_expression=raw_expression,
                gene_info=gene_info,
                mutation_ratio=float(category_features.get("mutation_ratio", 0.0)),
                survival_months=survival_months,
            )
            reports.append(report)
        return reports


class SearchAgent:
    """Clinical phenotype attribute helper."""

    def __init__(self, custom_attributes: Optional[List[str]] = None):
        self.custom_attributes = custom_attributes or []

    def generate_clinical_attributes(self) -> List[str]:
        base_attributes = [
            "年龄分层",
            "性别",
            "BMI",
            "收缩压",
            "舒张压",
            "糖化血红蛋白",
            "eGFR",
            "CRP",
            "吸烟史",
            "共病数量",
            "疾病分组",
            "既往慢性病史",
        ]
        return base_attributes + self.custom_attributes

    def search_gene_knowledge(self, gene_name: str) -> Dict[str, str]:
        return {
            "symbol": gene_name,
            "function": f"{gene_name} in chronic-disease pathway regulation",
            "disease_association": f"{gene_name} may contribute to cross-disease risk stratification",
        }


class ReasoningAgent:
    """Thin wrapper around case-based chronic-disease reasoning."""

    def __init__(self, case_database: Optional[List[Dict]] = None):
        self.case_database = case_database or []

    def retrieve_similar_cases(self, query_case: Dict, k: int = 3) -> List[Dict]:
        if not self.case_database:
            return []

        query_text = f"{query_case.get('genomic_report', '')} {query_case.get('clinical_report', '')}"
        query_tokens = set(query_text.split())
        similarities: List[Tuple[Dict, float]] = []
        for case in self.case_database:
            if case.get("patient_id") == query_case.get("patient_id"):
                continue
            case_text = f"{case.get('genomic_report', '')} {case.get('clinical_report', '')}"
            case_tokens = set(case_text.split())
            union = query_tokens | case_tokens
            similarity = len(query_tokens & case_tokens) / len(union) if union else 0.0
            enriched_case = dict(case)
            enriched_case["similarity"] = similarity
            similarities.append((enriched_case, similarity))

        similarities.sort(key=lambda item: item[1], reverse=True)
        return [case for case, _ in similarities[:k]]

    def hierarchical_survival_prediction(
        self,
        test_case: Dict,
        similar_cases: List[Dict],
    ) -> Dict[str, float | str | tuple]:
        if not similar_cases:
            return {
                "risk_level": "low_medium_risk",
                "survival_interval": (24.0, 36.0),
                "precise_prediction": 30.0,
                "confidence": 0.25,
            }

        survival_times = np.array([case["survival_time"] for case in similar_cases], dtype=float)
        weighted_mean = float(np.average(
            survival_times,
            weights=[max(case.get("similarity", 0.1), 0.1) for case in similar_cases],
        ))
        if weighted_mean <= 12:
            risk_level = "high_risk"
            interval = (0.0, 12.0)
        elif weighted_mean <= 24:
            risk_level = "high_medium_risk"
            interval = (12.0, 24.0)
        elif weighted_mean <= 36:
            risk_level = "low_medium_risk"
            interval = (24.0, 36.0)
        else:
            risk_level = "low_risk"
            interval = (36.0, 60.0)

        return {
            "risk_level": risk_level,
            "survival_interval": interval,
            "precise_prediction": weighted_mean,
            "confidence": float(min(0.4 + 0.1 * len(similar_cases), 0.9)),
        }


def main() -> None:
    print("Loaded chronic-disease agents")


if __name__ == "__main__":
    main()
