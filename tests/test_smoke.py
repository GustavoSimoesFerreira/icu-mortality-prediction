"""Offline tests for data cleaning and feature selection (no network)."""

import pandas as pd
import yaml

from src.data.load_iac import clean
from src.features.preprocess import split_columns

OUTCOME_COLUMNS = {
    "day_28_flg", "hosp_exp_flg", "icu_exp_flg", "mort_day_censored",
    "censor_flg", "icu_los_day", "hospital_los_day",
}


def test_no_outcome_columns_in_features():
    with open("configs/model.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cols = OUTCOME_COLUMNS | {"age", "gender_num", "age_band", "sofa_first"}
    df = pd.DataFrame({c: [0, 1] for c in cols})
    x, _y, groups = split_columns(df, cfg)
    assert not OUTCOME_COLUMNS & set(x.columns)
    assert "age_band" not in x.columns          # audit column, not a feature
    assert list(groups.columns) == ["gender_num", "age_band"]


def test_clean_strips_text_and_bands_age():
    cfg = {"target": {"column": "day_28_flg"}}
    df = pd.DataFrame({"day_28_flg": [0, 1, 0], "age": [30, 60, 90],
                       "day_icu_intime": ["Friday   ", "Monday ", "Sunday"]})
    out = clean(df, cfg)
    assert out["day_icu_intime"].tolist() == ["Friday", "Monday", "Sunday"]
    assert out["age_band"].astype(str).tolist() == ["<55", "55-69", "85+"]
