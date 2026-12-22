"""Streamlit demo for the ICU mortality project (live locally, examples when hosted).

Run locally with Ollama for the full experience:
    streamlit run app/streamlit_app.py

Without Ollama (e.g. on Streamlit Community Cloud) the risk tab still works;
the evidence-assistant and agent tabs show pre-generated examples.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make `src` importable regardless of where Streamlit is launched from.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from app.demo_utils import (
    EXAMPLE_AGENT,
    EXAMPLE_RAG,
    classify,
    metrics_at_threshold,
    ollama_available,
)
from src.data.load_iac import clean, download_dataset
from src.features.preprocess import load_split
from src.models.pipeline import make_pipeline

AGENT_CFG = os.path.join(REPO_ROOT, "configs", "agent.yaml")
MODEL_CFG = os.path.join(REPO_ROOT, "configs", "model.yaml")


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


@st.cache_resource(show_spinner="Loading model and data ...")
def load_context() -> dict:
    """Load (or fit once) the model and prepare the test set and SHAP explainer."""
    import shap

    with open(MODEL_CFG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    processed_path = _abs(cfg["input"]["processed_file"])
    cfg["input"]["processed_file"] = processed_path

    # On a fresh host (e.g. Streamlit Cloud) the gitignored parquet doesn't exist,
    # so build it once from the Open Access PhysioNet CSV.
    if not Path(processed_path).exists():
        with open(_abs("configs/data.yaml"), encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)
        data_cfg["dataset"]["raw_file"] = _abs(data_cfg["dataset"]["raw_file"])
        raw = download_dataset(data_cfg["dataset"]["raw_file"])
        raw = clean(raw, data_cfg)
        Path(processed_path).parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(processed_path, index=False)

    x_tr, x_te, y_tr, y_te, _g_tr, _g_te = load_split(cfg)
    x_te = x_te.reset_index(drop=True)
    y_te = y_te.reset_index(drop=True)

    # Same pipeline as train.py and the agent; on a fresh host it is fitted here.
    model_file = Path(_abs(cfg["paths"]["model_file"]))
    if model_file.exists():
        pipe = joblib.load(model_file)
    else:
        pipe = make_pipeline(x_tr, cfg).fit(x_tr, y_tr)
    pre, model = pipe.named_steps["pre"], pipe.named_steps["clf"]
    xt_te = pre.transform(x_te)
    probs = model.predict_proba(xt_te)[:, 1]

    explainer = shap.TreeExplainer(model)
    feature_names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
    return {
        "x_te": x_te, "y_te": y_te, "xt_te": xt_te, "probs": probs,
        "explainer": explainer, "feature_names": feature_names,
    }


def recommended_threshold(default: float = 0.10) -> float:
    """Threshold chosen by threshold_analysis.py (out-of-fold, train set)."""
    try:
        with open(_abs("reports/threshold_analysis.json"), encoding="utf-8") as f:
            return float(json.load(f)["recommended"]["threshold"])
    except (OSError, KeyError, TypeError, ValueError):
        return default


def load_agent_cfg() -> dict:
    with open(AGENT_CFG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def render_risk_tab(ctx: dict) -> None:
    st.subheader("Patient risk & explanation")
    n = len(ctx["x_te"])
    pid = st.number_input("Patient (test-set index)", 0, n - 1, 0, step=1)
    threshold = st.slider("Decision threshold", 0.01, 0.95, recommended_threshold(), 0.01)

    prob = float(ctx["probs"][pid])
    label = classify(prob, threshold)
    c1, c2 = st.columns(2)
    c1.metric("Predicted 28-day mortality risk", f"{prob:.1%}")
    c2.metric("Classification at this threshold", label)

    m = metrics_at_threshold(ctx["y_te"], ctx["probs"], threshold)
    st.caption(
        f"At threshold {threshold:.2f}, the model captures {m['recall']:.0%} of "
        f"deaths (precision {m['precision']:.0%}) on the test set. The threshold "
        "changes only the classification; the predicted risk and its explanation "
        "below come from the model and do not depend on it."
    )

    # What this threshold means across the whole test set.
    y = np.asarray(ctx["y_te"]) == 1
    flagged = np.asarray(ctx["probs"]) >= threshold
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Patients flagged", f"{flagged.sum()} of {len(y)}")
    t2.metric("Deaths caught", f"{(flagged & y).sum()} of {y.sum()}")
    t3.metric("Deaths missed", int((~flagged & y).sum()))
    t4.metric("False alarms", int((flagged & ~y).sum()))

    # Per-patient SHAP drivers.
    sv = np.asarray(ctx["explainer"].shap_values(ctx["xt_te"][pid : pid + 1]))
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    row_sv = sv[0]
    order = np.argsort(-np.abs(row_sv))[:8]
    drivers = pd.DataFrame(
        {
            "factor": [ctx["feature_names"][i] for i in order],
            "impact_on_risk": [float(row_sv[i]) for i in order],
        }
    )
    st.markdown("**Top factors for this patient** (red = increases risk, blue = decreases):")
    chart = alt.Chart(drivers).mark_bar().encode(
        x=alt.X("impact_on_risk:Q", title="SHAP value (log-odds of death)"),
        y=alt.Y("factor:N", sort=None, title=None),  # keep the order by importance
        color=alt.condition(
            "datum.impact_on_risk > 0", alt.value("#d62728"), alt.value("#1f77b4")
        ),
        tooltip=["factor", alt.Tooltip("impact_on_risk:Q", format=".3f")],
    )
    st.altair_chart(chart)


def render_evidence_tab(agent_cfg: dict, ollama_up: bool) -> None:
    st.subheader("Evidence assistant (RAG over PubMed)")
    if not ollama_up:
        st.info("Live mode needs a local Ollama server. Showing a pre-generated example.")
        st.markdown(f"**Q: {EXAMPLE_RAG['question']}**")
        st.write(EXAMPLE_RAG["answer"])
        st.caption("Sources: " + " | ".join(EXAMPLE_RAG["sources"]))
        return

    question = st.text_input("Ask a clinical question", EXAMPLE_RAG["question"])
    if st.button("Search evidence"):
        from src.rag.ask import answer, load_config
        rag_cfg = load_config(_abs(agent_cfg["rag_config"]))
        with st.spinner("Retrieving and generating ..."):
            reply, hits = answer(question, rag_cfg)
        st.write(reply)
        st.caption("Sources: " + " | ".join(f"[{i}] PMID {d['pmid']}" for i, (d, _) in enumerate(hits, 1)))


def render_agent_tab(agent_cfg: dict, ctx: dict, ollama_up: bool) -> None:
    st.subheader("Agentic clinical summary")
    if not ollama_up:
        st.info("Live mode needs a local Ollama server. Showing a pre-generated example.")
        st.markdown(f"**Patient {EXAMPLE_AGENT['patient']}**")
        st.write(EXAMPLE_AGENT["summary"])
        st.markdown("**Human review of this summary**")
        for note in EXAMPLE_AGENT["review"]:
            st.markdown(f"- {note}")
        return

    pid = st.number_input("Patient for the agent", 0, len(ctx["x_te"]) - 1, 0, step=1, key="agent_pid")
    if st.button("Run agent"):
        from src.agent.agent import run_agent
        with st.spinner("The agent is reasoning and calling tools ..."):
            summary = run_agent(int(pid), agent_cfg, verbose=False)
        st.write(summary)


def main() -> None:
    st.set_page_config(page_title="ICU Mortality AI", layout="wide")
    st.title("ICU Mortality Prediction — risk model, evidence RAG, and an agent")
    st.caption("Research/portfolio demo. Not for clinical use. Data: PhysioNet (Open Access).")

    agent_cfg = load_agent_cfg()
    ollama_up = ollama_available(agent_cfg["agent"]["host"])
    status = "🟢 Ollama connected (live mode)" if ollama_up else "🟡 Ollama offline (example mode)"
    st.sidebar.markdown(f"**LLM status:** {status}")

    ctx = load_context()
    tab1, tab2, tab3 = st.tabs(["Risk & explanation", "Evidence assistant", "Agent"])
    with tab1:
        render_risk_tab(ctx)
    with tab2:
        render_evidence_tab(agent_cfg, ollama_up)
    with tab3:
        render_agent_tab(agent_cfg, ctx, ollama_up)


if __name__ == "__main__":
    main()
