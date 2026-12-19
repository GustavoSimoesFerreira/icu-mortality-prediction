"""
Feature preprocessing for Step 2.

Responsibilities:
  * separate features, target and the columns used for the fairness audit,
  * load the data and make a stratified train/test split (one row per patient),
  * build an sklearn transformer that encodes categoricals and scales numerics.

Keeping these as small functions makes each one unit-testable without network.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_columns(df: pd.DataFrame, cfg: dict):
    """Return (X_raw, y, groups) with a shared index.

    groups holds the readable sensitive columns used later for the fairness audit.
    """
    target = cfg["target"]["column"]
    drop_cols = [c for c in cfg["features"]["drop_columns"] if c in df.columns]

    y = df[target].astype(int)
    x_raw = df.drop(columns=drop_cols + [target], errors="ignore")

    group_cols = [c for c in cfg["fairness"]["group_columns"] if c in df.columns]
    groups = df[group_cols].copy()
    return x_raw, y, groups

def build_preprocessor(x_raw: pd.DataFrame, cfg: dict) -> ColumnTransformer:
    """Impute missing values, then encode categoricals and scale numerics."""
    numeric_cols = x_raw.select_dtypes(include="number").columns.tolist()
    categorical_cols = [c for c in x_raw.columns if c not in numeric_cols]

    max_cats = cfg["features"].get("max_onehot_categories")

    numeric = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            max_categories=max_cats,
            sparse_output=False,
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric, numeric_cols),
            ("cat", categorical, categorical_cols),
        ],
        remainder="drop",
    )

def load_split(cfg: dict):
    """Load the processed data and make a stratified train/test split.

    The IAC dataset has exactly one row per patient, so a stratified row split
    is already patient-level. Returns x_tr, x_te, y_tr, y_te, g_tr, g_te.
    """
    df = pd.read_parquet(cfg["input"]["processed_file"])
    x_raw, y, groups = split_columns(df, cfg)
    return train_test_split(
        x_raw, y, groups,
        test_size=cfg["split"]["test_size"],
        random_state=cfg["split"]["random_state"],
        stratify=y,
    )