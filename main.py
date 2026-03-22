"""Entry point for the chronic-disease SurvAgent learning project."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

from src.agents import GenAgent, SearchAgent
from src.cot import COTGenerator, COTStorage
from src.data_preprocessing import FeatureExtractor, GeneDataProcessor
from src.gene_sets import CHRONIC_DISEASE_GENE_CATEGORIES, DEFAULT_GENE_KNOWLEDGE_BASE
from src.prediction import HierarchicalPredictor, PredictionResult, SurvivalEvaluator
from src.rag import CaseReport, RAGSystem, ReportGenerator
from src.simulation import export_simulated_dataset, generate_simulated_cohort


class SurvAgent:
    """Chronic-disease SurvAgent orchestrator."""

    def __init__(self, config_path: str = "config.json"):
        self.config = self._load_config(config_path)
        self.gene_processor = GeneDataProcessor(self.config["gene_categories"])
        self.feature_extractor = FeatureExtractor()
        self.search_agent = SearchAgent(self.config.get("clinical_attributes"))
        self.cot_generator = COTGenerator(
            model_name=self.config.get("model_name", "mock-llm"),
            llm_enabled=self.config.get("llm", {}).get("enabled", False),
        )
        self.cot_storage = COTStorage(self.config["cot_storage_path"])
        self.rag_system = RAGSystem(self.config["case_database_path"])
        self.report_generator = ReportGenerator()
        risk_levels = {
            level: tuple(value["interval"])
            for level, value in self.config["risk_levels"].items()
        }
        self.predictor = HierarchicalPredictor(risk_levels=risk_levels)
        self.evaluator = SurvivalEvaluator()
        self.gene_knowledge_base = self._load_gene_knowledge_base()
        self.gen_agent = GenAgent(
            gene_knowledge_base=self.gene_knowledge_base,
            model_name=self.config.get("model_name", "mock-llm"),
            max_genes_per_category=self.config.get("analysis", {}).get("max_genes_per_category", 3),
        )

    def _load_config(self, config_path: str) -> Dict:
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as file:
                return json.load(file)
        return {
            "data_path": "data/simulated",
            "output_path": "output",
            "model_name": "mock-llm",
            "case_database_path": "output/case_database.json",
            "cot_storage_path": "output/cot_storage.json",
            "max_similar_cases": 5,
            "confidence_threshold": 0.65,
            "gene_categories": CHRONIC_DISEASE_GENE_CATEGORIES,
            "clinical_attributes": SearchAgent().generate_clinical_attributes(),
            "risk_levels": {
                "high_risk": {"interval": [0, 12], "description": "高风险：0-12个月"},
                "high_medium_risk": {"interval": [12, 24], "description": "高中风险：12-24个月"},
                "low_medium_risk": {"interval": [24, 36], "description": "低中风险：24-36个月"},
                "low_risk": {"interval": [36, 72], "description": "低风险：36-72个月"},
            },
            "analysis": {"max_genes_per_category": 3},
            "simulation": {"n_patients": 180, "random_state": 42},
            "llm": {"enabled": False, "provider": "optional", "model": "mock-llm"},
        }

    def _load_gene_knowledge_base(self) -> Dict:
        return DEFAULT_GENE_KNOWLEDGE_BASE

    def build_simulated_cohort(self, n_patients: Optional[int] = None) -> List[Dict]:
        n = n_patients or int(self.config.get("simulation", {}).get("n_patients", 180))
        random_state = int(self.config.get("simulation", {}).get("random_state", 42))
        return generate_simulated_cohort(n_patients=n, random_state=random_state)

    def initialize_case_database(self, patient_data_list: List[Dict]) -> None:
        self.rag_system.clear()
        for patient_data in patient_data_list:
            genomic_report = self._summarize_genomic_for_case(patient_data)
            case = CaseReport(
                patient_id=patient_data["patient_id"],
                genomic_report=genomic_report,
                clinical_report=patient_data["clinical_report"],
                survival_time=float(patient_data["survival_time"]),
                event_status=int(patient_data["event_status"]),
                metadata=patient_data["metadata"],
            )
            self.rag_system.add_case(case)

    def process_single_patient(self, patient_data: Dict) -> PredictionResult:
        genomic_features = self._process_genomic_data(patient_data)
        genomic_reports = self.gen_agent.analyze_genomic_data(
            genomic_features,
            patient_data["expression_data"],
            survival_months=float(patient_data["survival_time"]),
        )
        genomic_report = self._combine_genomic_reports(genomic_reports)
        cot = self.cot_generator.generate_combined_cot(
            patient_data=patient_data,
            survival_time=float(patient_data["survival_time"]),
            genomic_report=genomic_report,
            clinical_report=patient_data.get("clinical_report", ""),
        )
        self.cot_storage.add_cot(cot)

        query_case = {
            "patient_id": patient_data["patient_id"],
            "genomic_report": genomic_report,
            "clinical_report": patient_data.get("clinical_report", ""),
            "metadata": patient_data["metadata"],
        }
        similar_cases = self.rag_system.retrieve_similar_cases(
            query_case,
            k=int(self.config.get("max_similar_cases", 5)),
        )
        prediction_result = self.predictor.hierarchical_survival_prediction(query_case, similar_cases)
        final_report = self.report_generator.generate_multimodal_report(query_case)
        prediction_result.reasoning_trace.append(final_report)

        if "survival_time" in patient_data:
            prediction_result.metrics = self.evaluator.evaluate_predictions(
                np.array([float(patient_data["survival_time"])]),
                np.array([prediction_result.predicted_survival]),
            )

        return prediction_result

    def _process_genomic_data(self, patient_data: Dict) -> Dict:
        return self.gene_processor.calculate_genomic_features(
            patient_data["expression_data"],
            patient_data.get("mutation_data"),
        )

    def _combine_genomic_reports(self, genomic_reports: List) -> str:
        if not genomic_reports:
            return "未识别到稳定的慢性病遗传风险模块。"
        blocks = []
        for report in genomic_reports:
            blocks.append(
                "\n".join(
                    [
                        f"【{report.category}】",
                        f"候选预后基因：{', '.join(report.prognostic_genes) or '无'}",
                        f"启发式相关度：{report.survival_correlation:.2f}",
                        f"置信度：{report.confidence_score:.2f}",
                        report.analysis_summary,
                    ]
                )
            )
        return "\n\n".join(blocks)

    def _summarize_genomic_for_case(self, patient_data: Dict) -> str:
        genomic_features = self._process_genomic_data(patient_data)
        reports = self.gen_agent.analyze_genomic_data(
            genomic_features,
            patient_data["expression_data"],
            survival_months=float(patient_data["survival_time"]),
        )
        return self._combine_genomic_reports(reports)

    def batch_process_patients(self, patient_data_list: List[Dict]) -> List[PredictionResult]:
        return [self.process_single_patient(patient_data) for patient_data in patient_data_list]

    def _save_batch_results(self, results: List[PredictionResult]) -> str:
        output_path = self.config["output_path"]
        os.makedirs(output_path, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(output_path, f"prediction_results_{timestamp}.json")
        payload = [
            {
                "patient_id": result.patient_id,
                "predicted_survival": result.predicted_survival,
                "predicted_interval": list(result.predicted_interval),
                "risk_level": result.risk_level,
                "confidence": result.confidence,
                "similar_cases": result.similar_cases,
                "reasoning_trace": result.reasoning_trace,
                "metrics": result.metrics,
            }
            for result in results
        ]
        with open(filename, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
        return filename

    def evaluate_model_performance(self, test_patients: List[Dict]) -> Dict[str, float]:
        true_times = []
        predicted_times = []
        for patient in test_patients:
            result = self.process_single_patient(patient)
            true_times.append(float(patient["survival_time"]))
            predicted_times.append(result.predicted_survival)
        return self.evaluator.evaluate_predictions(np.array(true_times), np.array(predicted_times))

    def export_simulated_inputs(self, cohort: List[Dict]) -> None:
        export_simulated_dataset(self.config.get("data_path", "data/simulated"), cohort)


def create_sample_data(n_patients: int = 12) -> List[Dict]:
    return generate_simulated_cohort(n_patients=n_patients, random_state=42)


def main() -> None:
    parser = argparse.ArgumentParser(description="慢性病 SurvAgent 学习型项目")
    parser.add_argument("--mode", type=str, default="single", choices=["single", "batch", "evaluate", "export-data"])
    parser.add_argument("--config", type=str, default="config.json")
    parser.add_argument("--patients", type=int, default=12)
    args = parser.parse_args()

    surv_agent = SurvAgent(args.config)
    os.makedirs(surv_agent.config["output_path"], exist_ok=True)
    cohort = surv_agent.build_simulated_cohort(n_patients=args.patients)
    surv_agent.export_simulated_inputs(cohort)
    surv_agent.initialize_case_database(cohort)

    if args.mode == "single":
        result = surv_agent.process_single_patient(cohort[0])
        print("=== 单个模拟患者预测结果 ===")
        print(f"患者ID: {result.patient_id}")
        print(f"预测生存时间: {result.predicted_survival:.1f} 个月")
        print(f"风险等级: {result.risk_level}")
        print(f"置信度: {result.confidence:.2f}")
        if result.metrics:
            print(f"C-index(单样本近似): {result.metrics['c_index']:.2f}")

    elif args.mode == "batch":
        results = surv_agent.batch_process_patients(cohort[: min(10, len(cohort))])
        output_file = surv_agent._save_batch_results(results)
        print(f"已完成 {len(results)} 个模拟患者处理，结果保存在: {output_file}")

    elif args.mode == "evaluate":
        metrics = surv_agent.evaluate_model_performance(cohort[: min(30, len(cohort))])
        print("=== 模型评估结果 ===")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    elif args.mode == "export-data":
        print(f"已导出模拟数据到 {surv_agent.config['data_path']}")


if __name__ == "__main__":
    main()
