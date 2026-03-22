"""Data preprocessing utilities for the chronic-disease SurvAgent prototype."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from fun.gene_sets_example import CHRONIC_DISEASE_GENE_CATEGORIES


def _ensure_upper_index(frame: pd.DataFrame) -> pd.DataFrame:
    copied = frame.copy()
    copied.index = copied.index.astype(str).str.upper()
    return copied


@dataclass
class CategoryFeatureSummary:
    category: str
    available_genes: List[str]
    category_mean: float
    category_median: float
    category_std: float
    mutation_ratio: float
    high_expression_genes: List[str]
    gene_scores: Dict[str, float]


class GeneDataProcessor:
    """Gene-expression and CNV feature processor for simulated chronic-disease data."""

    def __init__(self, gene_categories: Optional[Dict[str, List[str]]] = None):
        self.gene_categories = gene_categories or CHRONIC_DISEASE_GENE_CATEGORIES
        self.scaler = StandardScaler()

    def load_expression_data(self, file_path: str) -> pd.DataFrame:
        data = pd.read_csv(file_path, index_col=0)
        return _ensure_upper_index(data)

    def load_mutation_data(self, file_path: str) -> pd.DataFrame:
        return pd.read_csv(file_path, index_col=0)

    def calculate_genomic_features(
        self,
        expression_data: pd.DataFrame,
        mutation_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Dict]:
        expression_data = _ensure_upper_index(expression_data)
        features: Dict[str, Dict] = {}

        for category, genes in self.gene_categories.items():
            available_genes = [gene for gene in genes if gene in expression_data.index]
            if not available_genes:
                continue

            category_expression = expression_data.loc[available_genes]
            mean_expression = category_expression.mean(axis=1)
            median_expression = category_expression.median(axis=1)
            std_expression = category_expression.std(axis=1).fillna(0.0)
            gene_scores = (mean_expression.abs() + std_expression).sort_values(ascending=False)
            mutation_ratio = 0.0
            if mutation_data is not None:
                mutation_ratio = float(
                    self.calculate_mutation_ratio(mutation_data, available_genes).mean()
                )

            high_expression_threshold = float(mean_expression.quantile(0.7))
            high_expression_genes = mean_expression[mean_expression >= high_expression_threshold]

            summary = CategoryFeatureSummary(
                category=category,
                available_genes=available_genes,
                category_mean=float(mean_expression.mean()),
                category_median=float(median_expression.median()),
                category_std=float(std_expression.mean()),
                mutation_ratio=mutation_ratio,
                high_expression_genes=high_expression_genes.index.tolist(),
                gene_scores={gene: float(score) for gene, score in gene_scores.items()},
            )

            features[category] = {
                "mean_expression": mean_expression,
                "median_expression": median_expression,
                "std_expression": std_expression,
                "n_genes": len(available_genes),
                "mutation_ratio": mutation_ratio,
                "available_genes": available_genes,
                "high_expression_genes": summary.high_expression_genes,
                "gene_scores": summary.gene_scores,
                "category_mean": summary.category_mean,
                "category_median": summary.category_median,
                "category_std": summary.category_std,
            }

        return features

    def calculate_mutation_ratio(self, mutation_data: pd.DataFrame, genes: List[str]) -> pd.Series:
        mutation_genes = [gene for gene in genes if gene in mutation_data.columns]
        if not mutation_genes:
            return pd.Series(0.0, index=mutation_data.index, dtype=float)

        mutations = mutation_data.loc[:, mutation_genes]
        return mutations.mean(axis=1)

    def get_gene_annotations(self, genes: List[str]) -> Dict[str, Dict[str, Optional[str]]]:
        return {
            gene: {
                "symbol": gene,
                "name": gene.replace("_", " "),
                "evidence": "simulated chronic-disease knowledge base",
            }
            for gene in genes
        }

    def normalize_expression_data(self, expression_data: pd.DataFrame) -> pd.DataFrame:
        normalized = self.scaler.fit_transform(expression_data.T).T
        return pd.DataFrame(normalized, index=expression_data.index, columns=expression_data.columns)

    def filter_genes_by_expression(
        self,
        expression_data: pd.DataFrame,
        min_counts: float = 0.1,
    ) -> pd.DataFrame:
        gene_counts = expression_data.mean(axis=1)
        filtered_genes = gene_counts[gene_counts >= min_counts].index
        return expression_data.loc[filtered_genes]


class FeatureExtractor:
    """Generic statistical feature extractor."""

    def extract_statistical_features(self, data: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=data.index)
        features["mean"] = data.mean(axis=1)
        features["std"] = data.std(axis=1)
        features["median"] = data.median(axis=1)
        features["min"] = data.min(axis=1)
        features["max"] = data.max(axis=1)
        features["q25"] = data.quantile(0.25, axis=1)
        features["q75"] = data.quantile(0.75, axis=1)
        features["iqr"] = features["q75"] - features["q25"]
        return features

    def extract_expression_variance(
        self,
        expression_data: pd.DataFrame,
        group_labels: pd.Series,
    ) -> pd.DataFrame:
        features = pd.DataFrame(index=expression_data.index)
        for group in group_labels.unique():
            group_columns = group_labels[group_labels == group].index
            features[f"variance_{group}"] = expression_data.loc[:, group_columns].var(axis=1)

        features["total_variance"] = expression_data.var(axis=1)
        return features


def main() -> None:
    processor = GeneDataProcessor()
    print("Loaded chronic-disease gene processor")
    print(f"Gene categories: {', '.join(processor.gene_categories.keys())}")


if __name__ == "__main__":
    main()
