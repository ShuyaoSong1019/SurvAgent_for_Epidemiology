"""Survival prediction utilities for the chronic-disease SurvAgent prototype."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class PredictionResult:
    patient_id: str
    predicted_survival: float
    predicted_interval: Tuple[float, float]
    risk_level: str
    confidence: float
    similar_cases: List[Dict]
    reasoning_trace: List[str]
    metrics: Optional[Dict[str, float]] = None


class IntervalClassifier:
    """Heuristic interval classifier kept for architectural continuity."""

    def __init__(self, input_dim: int = 20):
        self.input_dim = input_dim

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        score = float(np.clip(features.mean(), -2.5, 2.5))
        high = np.clip(0.4 + score * 0.12, 0.05, 0.8)
        high_medium = np.clip(0.3 + score * 0.05, 0.05, 0.6)
        low_medium = np.clip(0.2 - score * 0.05, 0.05, 0.6)
        low = max(0.05, 1.0 - (high + high_medium + low_medium))
        probs = np.array([high, high_medium, low_medium, low], dtype=float)
        probs /= probs.sum()
        return probs.reshape(1, -1)


class SurvivalRegressor:
    """Weighted-average regressor retained as a named component."""

    def predict(self, reference_times: List[float], weights: Optional[List[float]] = None) -> float:
        if not reference_times:
            return 30.0
        if weights is None:
            return float(np.mean(reference_times))
        return float(np.average(reference_times, weights=weights))


class HierarchicalPredictor:
    def __init__(self, risk_levels: Optional[Dict[str, Tuple[float, float]]] = None):
        self.risk_levels = risk_levels or {
            "high_risk": (0.0, 12.0),
            "high_medium_risk": (12.0, 24.0),
            "low_medium_risk": (24.0, 36.0),
            "low_risk": (36.0, 72.0),
        }
        self.interval_classifier = IntervalClassifier(input_dim=20)
        self.regression_model = SurvivalRegressor()

    def hierarchical_survival_prediction(
        self,
        test_case: Dict,
        similar_cases: List[Dict],
        strategy: str = "ensemble",
    ) -> PredictionResult:
        predicted_level = self._predict_risk_level(test_case, similar_cases, strategy)
        precise_prediction = self._precise_time_prediction(
            test_case,
            similar_cases,
            self.risk_levels[predicted_level],
            strategy,
        )
        reasoning_trace = self._generate_reasoning_trace(
            test_case,
            similar_cases,
            predicted_level,
            precise_prediction,
        )
        confidence = self._calculate_prediction_confidence(similar_cases, predicted_level, precise_prediction)
        return PredictionResult(
            patient_id=test_case["patient_id"],
            predicted_survival=precise_prediction,
            predicted_interval=self.risk_levels[predicted_level],
            risk_level=predicted_level,
            confidence=confidence,
            similar_cases=similar_cases,
            reasoning_trace=reasoning_trace,
        )

    def _predict_risk_level(self, test_case: Dict, similar_cases: List[Dict], strategy: str) -> str:
        if not similar_cases:
            return "low_medium_risk"

        if strategy == "ensemble":
            votes = self._ensemble_risk_prediction(test_case, similar_cases)
        elif strategy == "weighted":
            votes = self._weighted_vote_prediction(test_case, similar_cases)
        else:
            votes = self._majority_vote_prediction(test_case, similar_cases)
        return max(votes, key=votes.get)

    def _ensemble_risk_prediction(self, test_case: Dict, similar_cases: List[Dict]) -> Dict[str, float]:
        votes = self._weighted_vote_prediction(test_case, similar_cases)
        feature_vector = np.concatenate(
            [
                self._extract_genomic_features(test_case["genomic_report"]),
                self._extract_clinical_features(
                    test_case.get("clinical_report", ""),
                    test_case.get("metadata", {}).get("clinical_features", {}),
                ),
            ]
        )
        probabilities = self.interval_classifier.predict_proba(feature_vector)[0]
        for level, probability in zip(self.risk_levels.keys(), probabilities):
            votes[level] += float(probability)
        return votes

    def _majority_vote_prediction(self, test_case: Dict, similar_cases: List[Dict]) -> Dict[str, float]:
        del test_case
        votes = {level: 0.0 for level in self.risk_levels}
        for case in similar_cases:
            votes[self._interval_from_survival(case["survival_time"])] += 1.0
        return votes

    def _weighted_vote_prediction(self, test_case: Dict, similar_cases: List[Dict]) -> Dict[str, float]:
        del test_case
        votes = {level: 0.0 for level in self.risk_levels}
        for case in similar_cases:
            votes[self._interval_from_survival(case["survival_time"])] += max(case.get("similarity", 0.1), 0.1)
        return votes

    def _precise_time_prediction(
        self,
        test_case: Dict,
        similar_cases: List[Dict],
        interval: Tuple[float, float],
        strategy: str,
    ) -> float:
        interval_cases = [
            case for case in similar_cases if interval[0] <= float(case["survival_time"]) < interval[1]
        ]
        reference_cases = interval_cases or similar_cases
        reference_times = [float(case["survival_time"]) for case in reference_cases]
        weights = [max(case.get("similarity", 0.1), 0.1) for case in reference_cases]
        base_prediction = (
            self.regression_model.predict(reference_times, weights)
            if strategy in {"ensemble", "weighted"}
            else self.regression_model.predict(reference_times)
        )

        clinical_features = self._extract_clinical_features(
            test_case.get("clinical_report", ""),
            test_case.get("metadata", {}).get("clinical_features", {}),
        )
        risk_shift = float(clinical_features[:5].sum())
        adjusted_prediction = base_prediction - risk_shift * 0.7 + float(clinical_features[5:].sum()) * 0.2
        return float(np.clip(adjusted_prediction, 6.0, 72.0))

    def _extract_genomic_features(self, genomic_report: str) -> np.ndarray:
        features = np.zeros(10, dtype=float)
        keyword_map = {
            0: "炎症",
            1: "代谢",
            2: "纤维化",
            3: "内皮",
            4: "氧化应激",
            5: "免疫",
            6: "高突变率",
            7: "高表达",
            8: "上调",
            9: "下调",
        }
        for index, term in keyword_map.items():
            features[index] = 1.0 if term in genomic_report else 0.0
        return features

    def _extract_clinical_features(
        self,
        clinical_report: str,
        clinical_features: Optional[Dict] = None,
    ) -> np.ndarray:
        clinical_features = clinical_features or {}
        features = np.zeros(10, dtype=float)
        features[0] = 1.0 if float(clinical_features.get("sbp", 120)) >= 140 or "高血压" in clinical_report else 0.0
        features[1] = 1.0 if float(clinical_features.get("hba1c", 5.6)) >= 6.5 or "HbA1c" in clinical_report else 0.0
        features[2] = 1.0 if float(clinical_features.get("egfr", 95)) < 60 or "eGFR" in clinical_report else 0.0
        features[3] = 1.0 if float(clinical_features.get("crp", 1.5)) >= 5.0 or "CRP" in clinical_report else 0.0
        features[4] = 1.0 if clinical_features.get("smoker", False) or "吸烟" in clinical_report else 0.0
        features[5] = float(clinical_features.get("age", 55)) / 100.0
        features[6] = float(clinical_features.get("bmi", 24)) / 40.0
        features[7] = min(float(clinical_features.get("comorbidity_count", 1)) / 5.0, 1.0)
        disease_group = str(clinical_features.get("disease_group", ""))
        features[8] = 1.0 if disease_group == "CKD" else 0.0
        features[9] = 1.0 if disease_group == "T2D" else 0.0
        return features

    def _generate_reasoning_trace(
        self,
        test_case: Dict,
        similar_cases: List[Dict],
        predicted_level: str,
        prediction: float,
    ) -> List[str]:
        interval = self.risk_levels[predicted_level]
        return [
            "开始慢性病分层生存推理。",
            f"基于 {len(similar_cases)} 个相似模拟病例进行病例库检索。",
            f"预测风险等级：{predicted_level}，对应区间 {interval[0]}-{interval[1]} 月。",
            f"综合基因模块与临床表型后，月级预测为 {prediction:.1f}。",
            f"基因组摘要：{test_case['genomic_report']}",
            f"临床表型摘要：{test_case.get('clinical_report', '')}",
        ]

    def _calculate_prediction_confidence(
        self,
        similar_cases: List[Dict],
        predicted_level: str,
        prediction: float,
    ) -> float:
        confidence = 0.35 + min(len(similar_cases), 5) * 0.08
        interval = self.risk_levels[predicted_level]
        if interval[0] <= prediction <= interval[1]:
            confidence += 0.15
        if similar_cases:
            confidence += min(np.mean([case.get("similarity", 0.0) for case in similar_cases]) * 0.2, 0.2)
        return float(min(confidence, 0.95))

    def _interval_from_survival(self, survival_time: float) -> str:
        for level, interval in self.risk_levels.items():
            if interval[0] <= float(survival_time) < interval[1]:
                return level
        return "low_risk"


class SurvivalEvaluator:
    def evaluate_predictions(
        self,
        true_times: np.ndarray,
        predicted_times: np.ndarray,
        events: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        del events
        metrics: Dict[str, float] = {}
        metrics["c_index"] = self._calculate_c_index(true_times, predicted_times)
        metrics["mae"] = float(np.mean(np.abs(true_times - predicted_times)))
        metrics["rmse"] = float(np.sqrt(np.mean((true_times - predicted_times) ** 2)))
        metrics["accuracy_6m"] = self._evaluate_interval_accuracy(true_times, predicted_times, interval=6.0)
        metrics["accuracy_12m"] = self._evaluate_interval_accuracy(true_times, predicted_times, interval=12.0)
        return metrics

    def _calculate_c_index(self, true_times: np.ndarray, predicted_times: np.ndarray) -> float:
        n = len(true_times)
        concordant = 0
        total = 0
        for i in range(n):
            for j in range(i + 1, n):
                if true_times[i] == true_times[j]:
                    continue
                total += 1
                if (predicted_times[i] - predicted_times[j]) * (true_times[i] - true_times[j]) > 0:
                    concordant += 1
        return float(concordant / total) if total else 0.0

    def _evaluate_interval_accuracy(
        self,
        true_times: np.ndarray,
        predicted_times: np.ndarray,
        interval: float,
    ) -> float:
        errors = np.abs(true_times - predicted_times)
        return float(np.mean(errors <= interval))


def main() -> None:
    print("Loaded chronic-disease prediction module")


if __name__ == "__main__":
    main()
