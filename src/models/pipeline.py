"""The single XGBoost pipeline shared by training, tuning, the agent and the demo.

Keeping preprocessing + model in one sklearn Pipeline, built in one place,
guarantees that every part of the project scores patients with the same model.
"""

from __future__ import annotations

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features.preprocess import build_preprocessor


def make_pipeline(x_tr, cfg: dict) -> Pipeline:
    """Return an UNFITTED preprocessing + XGBoost pipeline (no class weights)."""
    clf = XGBClassifier(
        **cfg["model"]["xgboost"],
        eval_metric="logloss",
        tree_method="hist",
        random_state=cfg["split"]["random_state"],
    )
    return Pipeline([("pre", build_preprocessor(x_tr, cfg)), ("clf", clf)])
