"""No post-issue column may ever be a model feature."""
from src import features as F


def test_no_leakage_in_allowed_features():
    bad = [c for c in F.ALLOWED if F.is_leakage(c)]
    assert bad == [], f"Leakage columns in allowed feature list: {bad}"


def test_no_leakage_in_model_features():
    bad = [c for c in F.MODEL_FEATURES if F.is_leakage(c)]
    assert bad == [], f"Leakage columns in model feature list: {bad}"


def test_pricing_excluded_from_scorecard():
    assert not set(F.PRICING) & set(F.MODEL_FEATURES)


def test_leakage_detector_catches_prefixes():
    assert F.is_leakage("hardship_amount")
    assert F.is_leakage("settlement_status")
    assert F.is_leakage("recoveries")
    assert not F.is_leakage("fico_mid")
