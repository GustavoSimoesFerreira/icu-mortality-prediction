"""Tools the agent can call: patient risk scoring and medical-evidence search.

- get_patient_risk: runs the trained risk model for one patient and returns the
  predicted 28-day mortality probability plus the top SHAP drivers for that
  patient (why the model thinks so).
- search_medical_evidence: retrieves the most relevant PubMed abstracts from the
  RAG index (same retrieval settings as the evidence assistant).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.features.preprocess import load_split
from src.models.pipeline import make_pipeline
from src.rag.ollama_client import OllamaClient
from src.rag.store import VectorStore

ABSTRACT_CHARS = 1500  # per source: enough for results and conclusions


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _clean_name(name: str) -> str:
    """Strip the ColumnTransformer prefixes (num__/cat__) for readability."""
    return name.split("__", 1)[-1]


@lru_cache(maxsize=1)
def _load_model_and_test(model_cfg_path: str, model_file: str):
    """Load the pipeline saved by train.py (or fit it once) + the test features."""
    model_cfg = _load_yaml(model_cfg_path)
    x_tr, x_te, y_tr, _y_te, _g_tr, _g_te = load_split(model_cfg)
    path = Path(model_file)
    if path.exists():
        pipe = joblib.load(path)
    else:
        pipe = make_pipeline(x_tr, model_cfg).fit(x_tr, y_tr)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, path)
    return pipe, x_te.reset_index(drop=True)


@lru_cache(maxsize=1)
def _cohort_quartiles(model_cfg_path: str) -> pd.DataFrame:
    """25th, 50th and 75th percentiles of each continuous feature in the training set.

    Binary flags (0/1) are left out: "low" or "high" means nothing for them.
    """
    x_tr = load_split(_load_yaml(model_cfg_path))[0].select_dtypes("number")
    continuous = [c for c in x_tr.columns if x_tr[c].dropna().nunique() > 2]
    return x_tr[continuous].quantile([0.25, 0.5, 0.75])


def _describe_value(raw: pd.Series, name: str, quartiles: pd.DataFrame) -> dict:
    """The patient's value and where it sits in the training cohort.

    The comparison is with the cohort, not with clinical reference ranges, so
    the LLM does not have to guess whether a number is high or low.
    """
    if name not in raw.index:
        return {}  # e.g. a one-hot category column
    value = raw[name]
    if pd.isna(value):
        return {"patient_value": "missing (imputed with the training median)"}
    if name not in quartiles.columns:  # binary flag or text
        return {"patient_value": value.item() if hasattr(value, "item") else value}
    q25, q50, q75 = quartiles[name]
    if value < q25:
        level = "low (below the 25th percentile of the cohort)"
    elif value > q75:
        level = "high (above the 75th percentile of the cohort)"
    else:
        level = "typical (between the 25th and 75th percentiles)"
    return {
        "patient_value": round(float(value), 2),
        "cohort_median": round(float(q50), 2),
        "vs_cohort": level,
    }


def get_patient_risk(patient_id: int, agent_cfg: dict) -> dict:
    """Predict 28-day mortality risk and the top drivers for one test patient."""
    import shap

    pipe, x_te = _load_model_and_test(agent_cfg["model_config"], agent_cfg["risk"]["model_file"])
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    feature_names = list(pre.get_feature_names_out())

    if patient_id < 0 or patient_id >= len(x_te):
        return {"error": f"patient_id must be between 0 and {len(x_te) - 1}"}

    row = x_te.iloc[[patient_id]]
    x = pre.transform(row)
    prob = float(clf.predict_proba(x)[0, 1])

    explainer = shap.TreeExplainer(clf)
    sv = np.asarray(explainer.shap_values(x))
    if sv.ndim == 3:  # (n, features, classes)
        sv = sv[:, :, 1]
    row_sv = sv[0]

    order = np.argsort(-np.abs(row_sv))[:5]
    raw = row.iloc[0]
    quartiles = _cohort_quartiles(agent_cfg["model_config"])
    drivers = []
    for i in order:
        name = _clean_name(feature_names[i])
        drivers.append({
            "factor": name,
            **_describe_value(raw, name, quartiles),
            "direction": "increases risk" if row_sv[i] > 0 else "decreases risk",
        })
    return {"patient_id": patient_id, "risk_28d_mortality": round(prob, 3), "top_drivers": drivers}


def search_medical_evidence(query: str, agent_cfg: dict) -> str:
    """Return the most relevant PubMed abstracts for a query, numbered [1], [2], ..."""
    if not query or not query.strip():
        return "No query provided; cannot search for evidence."

    rag_cfg = _load_yaml(agent_cfg["rag_config"])
    store = VectorStore.load(rag_cfg["paths"]["index_file"], rag_cfg["paths"]["docs_file"])
    client = OllamaClient(
        rag_cfg["ollama"]["host"],
        rag_cfg["ollama"]["embed_model"],
        agent_cfg["agent"]["gen_model"],
        rag_cfg["ollama"]["timeout"],
    )
    query_vector = client.embed(f"search_query: {query}")
    hits = store.search(
        query_vector,
        k=rag_cfg["retrieval"]["top_k"],
        min_score=rag_cfg["retrieval"].get("min_score"),
    )
    overlap = rag_cfg["chunking"]["overlap"]
    lines = []
    for i, (doc, _) in enumerate(hits, 1):
        text = store.article_text(doc["pmid"], overlap)[:ABSTRACT_CHARS]
        lines.append(f"[{i}] {doc['title']} (PMID {doc['pmid']}): {text}")
    return "\n".join(lines) if lines else "No relevant evidence found."
