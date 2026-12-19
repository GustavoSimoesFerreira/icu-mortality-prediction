"""Helpers for the Streamlit demo, kept free of Streamlit so they are unit-testable."""

from __future__ import annotations

import numpy as np
import requests
from sklearn.metrics import confusion_matrix


def ollama_available(host: str, timeout: float = 2.0) -> bool:
    """Return True if a local Ollama server responds, else False.

    Used to switch the demo between live LLM mode and pre-generated examples.
    """
    try:
        requests.get(host, timeout=timeout)
        return True
    except requests.exceptions.RequestException:
        return False


def classify(prob: float, threshold: float) -> str:
    """Label a predicted risk against the decision threshold."""
    return "HIGH RISK" if prob >= threshold else "lower risk"


def metrics_at_threshold(y_true, y_prob, threshold: float) -> dict:
    """Recall and precision on the test set at a given decision threshold."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    _tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return {"recall": round(float(recall), 3), "precision": round(float(precision), 3)}


# --- Pre-generated examples shown when Ollama is not available (hosted demo) ---

# Taken verbatim from reports/rag_eval.csv; labelled grounded in the human review.
EXAMPLE_RAG = {
    "question": "Does infection modify the relationship between leukocyte count and mortality?",
    "answer": (
        "Infection modifies the relationship between leukocyte count and mortality. "
        "In patients admitted with non-infective illnesses, higher leukocyte counts are "
        "associated with increased mortality risk, peaking at a leukocyte count of "
        "40 × 109/L [1]. However, in patients admitted with infection, leukocytosis "
        "does not affect the odds of mortality, indicating that the presence of "
        "infection determines the prognostic significance of leukocyte counts [1].\n\n"
        "The evidence is limited to critically ill patients in Australian and New "
        "Zealand ICUs, which may limit the generalizability to other populations or "
        "settings."
    ),
    "sources": [
        (
            "[1] How infection affects the relationship between leukocyte count and "
            "mortality risk in intensive care (PMID 42149358)"
        ),
    ],
}

EXAMPLE_AGENT = {
    "patient": 0,
    "summary": (
        "The predicted 28-day mortality risk for patient 0 is low, with the main driver "
        "being an elevated admission pCO2, which increases mortality risk [1]. The "
        "literature indicates that elevated arterial CO2 tension is associated with poor "
        "outcomes in critically ill patients, reflecting respiratory or circulatory "
        "dysfunction [1]."
    ),
}
