"""Demonstrations for the chronic-disease SurvAgent prototype."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import SurvAgent, create_sample_data


def demo_single_patient():
    print("=== 单个慢性病模拟患者演示 ===\n")
    surv_agent = SurvAgent()
    patients = create_sample_data(12)
    surv_agent.export_simulated_inputs(patients)
    surv_agent.initialize_case_database(patients)
    result = surv_agent.process_single_patient(patients[0])

    print(f"患者ID: {result.patient_id}")
    print(f"预测生存时间: {result.predicted_survival:.1f} 个月")
    print(f"风险等级: {result.risk_level}")
    print(f"预测区间: {result.predicted_interval[0]} - {result.predicted_interval[1]} 个月")
    print(f"置信度: {result.confidence:.2f}")
    print("\n推理轨迹前4条：")
    for step in result.reasoning_trace[:4]:
        print(f"- {step}")

    os.makedirs("output", exist_ok=True)
    with open("output/demo_results.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "patient_id": result.patient_id,
                "predicted_survival": result.predicted_survival,
                "risk_level": result.risk_level,
                "confidence": result.confidence,
                "timestamp": datetime.now().isoformat(),
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
    return result


def demo_batch_processing():
    print("\n=== 批量处理演示 ===\n")
    surv_agent = SurvAgent()
    patients = create_sample_data(18)
    surv_agent.export_simulated_inputs(patients)
    surv_agent.initialize_case_database(patients)
    results = surv_agent.batch_process_patients(patients[:5])
    for result in results:
        print(
            f"患者 {result.patient_id}: {result.predicted_survival:.1f} 月，"
            f"{result.risk_level}，置信度 {result.confidence:.2f}"
        )
    return results


def demo_evaluation():
    print("\n=== 模型评估演示 ===\n")
    surv_agent = SurvAgent()
    patients = create_sample_data(30)
    surv_agent.export_simulated_inputs(patients)
    surv_agent.initialize_case_database(patients)
    metrics = surv_agent.evaluate_model_performance(patients[:12])
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    return metrics


def main():
    os.makedirs("output", exist_ok=True)
    results = {
        "single": str(demo_single_patient()),
        "batch": str(demo_batch_processing()),
        "evaluation": str(demo_evaluation()),
    }
    with open("output/demo_summary.json", "w", encoding="utf-8") as file:
        json.dump({"timestamp": datetime.now().isoformat(), "results": results}, file, ensure_ascii=False, indent=2)
    print("\n演示完成，摘要已写入 output/demo_summary.json")


if __name__ == "__main__":
    main()
