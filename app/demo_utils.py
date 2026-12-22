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
        "The predicted 28-day mortality risk for patient 0 is 2.3%. The top driver "
        "identified is the patient's pCO2 value of 27.0 mmHg, which is low compared to "
        "the cohort median of 41.0 mmHg. Evidence from multiple studies suggests that "
        "low pCO2 levels within the first 24 hours of ICU admission may be associated "
        "with increased mortality risk [1], [2], [3]. Specifically, a U-shaped "
        "association was found between PaCO2 levels and in-hospital mortality in "
        "patients with various conditions, with the lowest mortality risk observed at "
        "PaCO2 levels around 35-45 mmHg [2], [3]. While normocapnia and mild "
        "hypercapnia may be associated with a more favorable prognosis for "
        "sepsis-associated encephalopathy patients [3], the overall trend indicates "
        "that low pCO2 levels may pose a risk. Therefore, monitoring and managing pCO2 "
        "levels within the optimal range is crucial for patient outcomes.\n\n"
        "[1] Early hypoxemia and hypercapnia within 24 hours of intensive care unit "
        "admission and 30-day mortality in adult ICU admissions with invasive "
        "mechanical ventilation during the ICU stay (PMID 42570531)\n\n"
        "[2] Optimal Targets of the First 24-h Partial Pressure of Carbon Dioxide in "
        "Patients with Cerebral Injury: Data from the MIMIC-III and IV Database "
        "(PMID 34331211)\n\n"
        "[3] Association between the first 24 hours PaCO2 and all-cause mortality of "
        "patients suffering from sepsis-associated encephalopathy after ICU admission "
        "(PMID 37874838)"
    ),
    "review": [
        (
            "Correct: 27 mmHg is below the cohort's 25th percentile, and both "
            "U-shaped studies place the lowest mortality above it."
        ),
        (
            "Not supported: '35-45 mmHg'. The sources report a nadir of 39.5 mmHg "
            "[2] and a cut-off of 36.3 mmHg [3]."
        ),
        "[1] studies hypoxemia and hypercapnia (high CO2), not low pCO2.",
        (
            "[2] and [3] studied cerebral injury and sepsis-associated "
            "encephalopathy, not a general ICU population."
        ),
        (
            "The last sentence is a management recommendation that no source "
            "makes, although the prompt forbids it."
        ),
    ],
}
