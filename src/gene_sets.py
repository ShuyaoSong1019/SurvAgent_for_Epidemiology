"""Reusable chronic-disease gene sets and lightweight knowledge base."""

from __future__ import annotations

from typing import Dict, List


CHRONIC_DISEASE_GENE_CATEGORIES: Dict[str, List[str]] = {
    "Inflammation_and_Immune_Signaling": ["IL6", "TNF", "CRP", "NFKB1", "STAT3", "CXCL8"],
    "Metabolic_Regulation": ["PPARG", "SLC2A4", "IRS1", "GCK", "AKT2", "ADIPOQ"],
    "Fibrosis_and_Tissue_Remodeling": ["TGFB1", "COL1A1", "MMP9", "TIMP1", "FN1", "CTGF"],
    "Endothelial_and_Vascular_Function": ["NOS3", "VEGFA", "KDR", "EDN1", "VCAM1", "ICAM1"],
    "Oxidative_Stress_Response": ["SOD2", "CAT", "GPX1", "NFE2L2", "HMOX1", "NOX4"],
    "Neurohormonal_and_Cytokine_Axis": ["ACE", "AGT", "REN", "IL1B", "CCL2", "TGFB2"],
}


DEFAULT_GENE_KNOWLEDGE_BASE: Dict[str, Dict] = {
    "IL6": {
        "function": "promotes inflammation-related chronic disease progression",
        "pathway": "JAK/STAT inflammatory signaling",
        "disease_association": "cardiometabolic and renal inflammation",
        "evidence_sources": ["MSigDB", "DisGeNET"],
    },
    "TNF": {
        "function": "drives inflammatory burden and endothelial dysfunction",
        "pathway": "TNF signaling",
        "disease_association": "atherosclerosis, diabetes, CKD",
        "evidence_sources": ["MSigDB", "OMIM"],
    },
    "PPARG": {
        "function": "modulates lipid and glucose metabolism",
        "pathway": "PPAR signaling",
        "disease_association": "type 2 diabetes and obesity-related risk",
        "evidence_sources": ["MSigDB", "DisGeNET"],
    },
    "TGFB1": {
        "function": "promotes fibrosis and extracellular matrix remodeling",
        "pathway": "TGF-beta signaling",
        "disease_association": "renal fibrosis and cardiovascular remodeling",
        "evidence_sources": ["OMIM", "DisGeNET"],
    },
    "NOS3": {
        "function": "supports endothelial nitric oxide bioavailability",
        "pathway": "endothelial function regulation",
        "disease_association": "vascular dysfunction and hypertension",
        "evidence_sources": ["MSigDB"],
    },
    "NFE2L2": {
        "function": "coordinates oxidative stress responses",
        "pathway": "antioxidant response",
        "disease_association": "oxidative injury in chronic disease",
        "evidence_sources": ["DisGeNET"],
    },
    "ACE": {
        "function": "modulates renin-angiotensin activity",
        "pathway": "RAAS pathway",
        "disease_association": "hypertension, CKD and heart failure risk",
        "evidence_sources": ["OMIM", "DisGeNET"],
    },
}
