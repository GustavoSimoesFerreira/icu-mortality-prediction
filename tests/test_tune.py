"""Offline test for the tuning module — no data or model needed."""

from src.models.tune import build_search_space


def test_build_search_space_prefixes_keys():
    tcfg = {"search_space": {"n_estimators": [100, 200], "max_depth": [3, 4]}}
    space = build_search_space(tcfg)
    assert space == {"clf__n_estimators": [100, 200], "clf__max_depth": [3, 4]}
