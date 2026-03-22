"""Chain-of-thought helpers for chronic-disease reasoning."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class ChainOfThought:
    patient_id: str
    genomic_report: str
    clinical_report: str
    survival_time: float
    prediction: float
    reasoning_steps: List[str]
    confidence: float
    critique: Optional[str] = None
    optimized_reasoning: Optional[str] = None


class COTGenerator:
    """Mock-first CoT generator with an optional external-LLM hook."""

    def __init__(self, model_name: str = "mock-llm", llm_enabled: bool = False):
        self.model_name = model_name
        self.llm_enabled = llm_enabled
        self.llm = self._initialize_llm()

    def _initialize_llm(self):
        return None

    def generate_genomic_cot(
        self,
        patient_data: Dict,
        survival_time: float,
        genomic_report: str,
    ) -> ChainOfThought:
        return self.generate_combined_cot(
            patient_data=patient_data,
            survival_time=survival_time,
            genomic_report=genomic_report,
            clinical_report=patient_data.get("clinical_report", ""),
        )

    def generate_combined_cot(
        self,
        patient_data: Dict,
        survival_time: float,
        genomic_report: str,
        clinical_report: str,
    ) -> ChainOfThought:
        reasoning_steps = self._mock_reasoning_steps(patient_data, genomic_report, clinical_report)
        prediction = self._estimate_prediction(patient_data, survival_time)
        confidence = self._calculate_confidence(reasoning_steps, prediction)
        cot = ChainOfThought(
            patient_id=patient_data.get("patient_id", patient_data.get("id", "Unknown")),
            genomic_report=genomic_report,
            clinical_report=clinical_report,
            survival_time=survival_time,
            prediction=prediction,
            reasoning_steps=reasoning_steps,
            confidence=confidence,
        )
        return self._self_critique_optimization(cot)

    def _mock_reasoning_steps(
        self,
        patient_data: Dict,
        genomic_report: str,
        clinical_report: str,
    ) -> List[str]:
        disease_group = patient_data.get("disease_group", "跨病种")
        return [
            f"步骤1：识别 {disease_group} 场景下的关键遗传模块，优先关注炎症、代谢与纤维化相关信号。",
            f"步骤2：综合基因报告中的异常模式：{genomic_report.splitlines()[0] if genomic_report else '暂无显著异常'}。",
            f"步骤3：整合临床表型证据：{clinical_report or '未提供临床摘要'}。",
            "步骤4：将基因-表型一致性映射到预后风险分层，并估计月级生存时间。",
            "步骤5：标记不确定性来源，包括模拟数据噪声、跨病种异质性与知识库先验。",
        ]

    def _estimate_prediction(self, patient_data: Dict, survival_time: float) -> float:
        clinical = patient_data.get("clinical_features", {})
        risk_penalty = 0.0
        risk_penalty += max(float(clinical.get("comorbidity_count", 0)) - 1, 0) * 1.2
        risk_penalty += max(float(clinical.get("crp", 0)) - 3.0, 0.0) * 0.3
        risk_penalty += max(float(clinical.get("hba1c", 5.8)) - 6.0, 0.0) * 1.5
        risk_penalty += max(75.0 - float(clinical.get("egfr", 90.0)), 0.0) * 0.08
        adjusted = survival_time - risk_penalty + 2.0
        return float(np.clip(adjusted, 6.0, 72.0))

    def _calculate_confidence(self, reasoning_steps: List[str], prediction: float) -> float:
        confidence = 0.45 + 0.05 * len(reasoning_steps)
        if 6.0 <= prediction <= 72.0:
            confidence += 0.1
        return float(min(confidence, 0.95))

    def _self_critique_optimization(self, cot: ChainOfThought) -> ChainOfThought:
        critique = (
            "批判性复核：当前推理依赖模拟队列与启发式规则，"
            "应在真实慢性病队列中验证基因模块、临床表型与结局定义的一致性。"
        )
        optimized_steps = list(cot.reasoning_steps)
        optimized_steps.append("步骤6：对跨病种迁移保持谨慎，后续需在单病种子集中做敏感性分析。")
        cot.critique = critique
        cot.optimized_reasoning = "\n".join(optimized_steps)
        cot.reasoning_steps = optimized_steps
        cot.confidence = float(min(cot.confidence + 0.05, 0.99))
        return cot

    def evaluate_cot_quality(self, cot: ChainOfThought) -> Dict[str, float | Dict[str, float] | str]:
        quality_metrics = {
            "logical_consistency": self._evaluate_logical_consistency(cot),
            "completeness": self._evaluate_completeness(cot),
            "clinical_relevance": self._evaluate_clinical_relevance(cot),
            "prediction_accuracy": self._evaluate_prediction_accuracy(cot),
            "transparency": self._evaluate_transparency(cot),
        }
        overall_score = float(np.mean(list(quality_metrics.values())))
        return {
            "metrics": quality_metrics,
            "overall_score": overall_score,
            "feedback": self._generate_feedback(quality_metrics),
        }

    def _evaluate_logical_consistency(self, cot: ChainOfThought) -> float:
        return 0.85 if len(cot.reasoning_steps) >= 5 else 0.5

    def _evaluate_completeness(self, cot: ChainOfThought) -> float:
        required_terms = ["基因", "临床", "风险", "不确定"]
        text = " ".join(cot.reasoning_steps)
        return float(sum(term in text for term in required_terms) / len(required_terms))

    def _evaluate_clinical_relevance(self, cot: ChainOfThought) -> float:
        clinical_terms = ["血压", "糖化", "eGFR", "炎症", "共病", "生存"]
        text = cot.clinical_report + " " + " ".join(cot.reasoning_steps)
        return float(min(sum(term in text for term in clinical_terms) / 4.0, 1.0))

    def _evaluate_prediction_accuracy(self, cot: ChainOfThought) -> float:
        error = abs(cot.prediction - cot.survival_time)
        return float(max(0.0, 1 - error / 48.0))

    def _evaluate_transparency(self, cot: ChainOfThought) -> float:
        markers = ["步骤1", "步骤2", "步骤3", "步骤4"]
        text = " ".join(cot.reasoning_steps)
        return float(sum(marker in text for marker in markers) / len(markers))

    def _generate_feedback(self, quality_metrics: Dict[str, float]) -> str:
        parts = [f"- {metric}: {score:.2f}" for metric, score in quality_metrics.items()]
        return "思维链质量评估：\n" + "\n".join(parts)


class COTStorage:
    """JSON-based storage for CoT records."""

    def __init__(self, storage_path: str = "cot_storage.json"):
        self.storage_path = storage_path
        self.cots: List[ChainOfThought] = []
        self.load_from_disk()

    def add_cot(self, cot: ChainOfThought) -> None:
        self.cots.append(cot)
        self._save_to_disk()

    def get_similar_cots(self, cot: ChainOfThought, k: int = 3) -> List[ChainOfThought]:
        ranked = sorted(
            self.cots,
            key=lambda stored: self._calculate_similarity(cot, stored),
            reverse=True,
        )
        return ranked[:k]

    def _calculate_similarity(self, cot1: ChainOfThought, cot2: ChainOfThought) -> float:
        tokens1 = set((cot1.genomic_report + " " + cot1.clinical_report).split())
        tokens2 = set((cot2.genomic_report + " " + cot2.clinical_report).split())
        union = tokens1 | tokens2
        return len(tokens1 & tokens2) / len(union) if union else 0.0

    def _save_to_disk(self) -> None:
        serializable = [
            {
                "patient_id": cot.patient_id,
                "genomic_report": cot.genomic_report,
                "clinical_report": cot.clinical_report,
                "survival_time": cot.survival_time,
                "prediction": cot.prediction,
                "reasoning_steps": cot.reasoning_steps,
                "confidence": cot.confidence,
                "critique": cot.critique,
                "optimized_reasoning": cot.optimized_reasoning,
            }
            for cot in self.cots
        ]
        with open(self.storage_path, "w", encoding="utf-8") as file:
            json.dump(serializable, file, ensure_ascii=False, indent=2)

    def load_from_disk(self) -> None:
        self.cots = []
        if not os.path.exists(self.storage_path):
            return
        with open(self.storage_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        for item in data:
            self.cots.append(
                ChainOfThought(
                    patient_id=item["patient_id"],
                    genomic_report=item["genomic_report"],
                    clinical_report=item["clinical_report"],
                    survival_time=float(item["survival_time"]),
                    prediction=float(item["prediction"]),
                    reasoning_steps=list(item["reasoning_steps"]),
                    confidence=float(item["confidence"]),
                    critique=item.get("critique"),
                    optimized_reasoning=item.get("optimized_reasoning"),
                )
            )


def main() -> None:
    print("Loaded chronic-disease CoT module")


if __name__ == "__main__":
    main()
