"""Synthetic chronic-disease cohort generation for the migrated SurvAgent project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.gene_sets import CHRONIC_DISEASE_GENE_CATEGORIES


DISEASE_GROUPS = ["CVD", "T2D", "CKD"]


def _flatten_gene_list() -> List[str]:
    seen: List[str] = []
    for genes in CHRONIC_DISEASE_GENE_CATEGORIES.values():
        for gene in genes:
            if gene not in seen:
                seen.append(gene)
    return seen


def _clinical_report(features: Dict) -> str:
    pieces = [
        f"{features['disease_group']} 场景",
        f"年龄 {features['age']} 岁",
        f"BMI {features['bmi']:.1f}",
        f"SBP {features['sbp']:.0f} mmHg",
        f"HbA1c {features['hba1c']:.1f}%",
        f"eGFR {features['egfr']:.0f}",
        f"CRP {features['crp']:.1f}",
        "有吸烟史" if features["smoker"] else "无吸烟史",
        f"共病 {features['comorbidity_count']} 项",
    ]
    risk_terms = []
    if features["sbp"] >= 140:
        risk_terms.append("高血压")
    if features["hba1c"] >= 6.5:
        risk_terms.append("HbA1c 升高")
    if features["egfr"] < 60:
        risk_terms.append("eGFR 下降")
    if features["crp"] >= 5:
        risk_terms.append("CRP 升高")
    if features["smoker"]:
        risk_terms.append("吸烟")
    if features["comorbidity_count"] >= 3:
        risk_terms.append("共病负担高")
    if risk_terms:
        pieces.append("风险特征：" + "、".join(risk_terms))
    return "；".join(pieces)


def generate_simulated_patient(index: int, rng: np.random.Generator) -> Dict:
    disease_group = DISEASE_GROUPS[index % len(DISEASE_GROUPS)]
    age = int(rng.integers(45, 81))
    bmi = float(rng.normal(27.0, 4.0))
    sbp = float(rng.normal(138.0 if disease_group != "CKD" else 145.0, 12.0))
    dbp = float(rng.normal(84.0, 8.0))
    hba1c = float(rng.normal(6.1 if disease_group != "T2D" else 7.4, 0.9))
    egfr = float(rng.normal(88.0 if disease_group != "CKD" else 52.0, 14.0))
    crp = float(max(rng.normal(3.5, 2.0), 0.2))
    smoker = bool(rng.random() < 0.28)
    comorbidity_count = int(rng.integers(1, 5))
    sex = "Male" if rng.random() < 0.5 else "Female"

    risk_score = (
        (age - 50) * 0.08
        + max(sbp - 130, 0) * 0.07
        + max(hba1c - 6.0, 0) * 1.5
        + max(70 - egfr, 0) * 0.10
        + crp * 0.6
        + comorbidity_count * 1.5
        + (4.0 if smoker else 0.0)
        + (3.0 if disease_group == "CKD" else 0.0)
        + (2.5 if disease_group == "T2D" else 0.0)
    )
    baseline = 58.0 - risk_score
    survival_time = float(np.clip(rng.normal(baseline, 5.0), 6.0, 72.0))
    event_probability = float(np.clip(0.15 + risk_score / 45.0, 0.1, 0.95))
    event_status = int(rng.random() < event_probability)

    genes = _flatten_gene_list()
    expression_values = []
    mutation_rows = []
    for gene in genes:
        category_bonus = 0.0
        for category, category_genes in CHRONIC_DISEASE_GENE_CATEGORIES.items():
            if gene not in category_genes:
                continue
            if category == "Inflammation_and_Immune_Signaling":
                category_bonus = crp * 0.12
            elif category == "Metabolic_Regulation":
                category_bonus = max(hba1c - 5.6, 0.0) * 0.35
            elif category == "Fibrosis_and_Tissue_Remodeling":
                category_bonus = max(65 - egfr, 0.0) * 0.04
            elif category == "Endothelial_and_Vascular_Function":
                category_bonus = max(sbp - 120, 0.0) * 0.02
            elif category == "Oxidative_Stress_Response":
                category_bonus = max(bmi - 24, 0.0) * 0.06
            elif category == "Neurohormonal_and_Cytokine_Axis":
                category_bonus = comorbidity_count * 0.18
            break

        gene_base = rng.normal(1.0, 0.25)
        replicates = gene_base + category_bonus + rng.normal(0.0, 0.08, size=3)
        expression_values.append(replicates)
        mutation_probability = float(np.clip(0.08 + category_bonus * 0.05 + risk_score / 100.0, 0.05, 0.65))
        mutation_rows.append((rng.random(3) < mutation_probability).astype(int))

    expression_data = pd.DataFrame(
        np.array(expression_values),
        index=genes,
        columns=["rep_1", "rep_2", "rep_3"],
    )
    mutation_data = pd.DataFrame(
        np.array(mutation_rows).T,
        index=["cnv_rep_1", "cnv_rep_2", "cnv_rep_3"],
        columns=genes,
    )

    clinical_features = {
        "age": age,
        "gender": sex,
        "bmi": round(bmi, 2),
        "sbp": round(sbp, 2),
        "dbp": round(dbp, 2),
        "hba1c": round(hba1c, 2),
        "egfr": round(egfr, 2),
        "crp": round(crp, 2),
        "smoker": smoker,
        "comorbidity_count": comorbidity_count,
        "disease_group": disease_group,
    }

    return {
        "patient_id": f"P{index + 1:03d}",
        "disease_group": disease_group,
        "age": age,
        "gender": sex,
        "survival_time": round(survival_time, 2),
        "event_status": event_status,
        "expression_data": expression_data,
        "mutation_data": mutation_data,
        "clinical_features": clinical_features,
        "clinical_report": _clinical_report(clinical_features),
        "metadata": {
            "age": age,
            "gender": sex,
            "disease_group": disease_group,
            "clinical_features": clinical_features,
        },
    }


def generate_simulated_cohort(n_patients: int = 180, random_state: int = 42) -> List[Dict]:
    rng = np.random.default_rng(random_state)
    return [generate_simulated_patient(index, rng) for index in range(n_patients)]


def export_simulated_dataset(output_dir: str, cohort: List[Dict]) -> None:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    gene_map_path = target / "gene_category_map.json"
    with gene_map_path.open("w", encoding="utf-8") as file:
        json.dump(CHRONIC_DISEASE_GENE_CATEGORIES, file, ensure_ascii=False, indent=2)

    clinical_rows = []
    outcome_rows = []
    expression_matrix = {}
    cnv_matrix = {}
    for patient in cohort:
        patient_id = patient["patient_id"]
        clinical_row = {"patient_id": patient_id, **patient["clinical_features"], "clinical_report": patient["clinical_report"]}
        outcome_row = {
            "patient_id": patient_id,
            "disease_group": patient["disease_group"],
            "survival_time": patient["survival_time"],
            "event_status": patient["event_status"],
        }
        clinical_rows.append(clinical_row)
        outcome_rows.append(outcome_row)
        expression_matrix[patient_id] = patient["expression_data"].mean(axis=1)
        cnv_matrix[patient_id] = patient["mutation_data"].mean(axis=0)

    pd.DataFrame(clinical_rows).to_csv(target / "clinical_features.csv", index=False)
    pd.DataFrame(outcome_rows).to_csv(target / "survival_outcomes.csv", index=False)
    pd.DataFrame(expression_matrix).to_csv(target / "expression_matrix.csv")
    pd.DataFrame(cnv_matrix).to_csv(target / "cnv_matrix.csv")


def main() -> None:
    cohort = generate_simulated_cohort(n_patients=12, random_state=42)
    export_simulated_dataset("data/simulated", cohort)
    print("Exported simulated chronic-disease cohort")


if __name__ == "__main__":
    main()
