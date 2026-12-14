"""Challenger input: no leakage or pricing, and categories fixed on the development sample."""
import numpy as np
import pandas as pd

from src import features as F
from src.challenger import challenger_features, prepare_frame


def test_challenger_features_are_scorecard_candidates():
    feats = challenger_features()
    assert feats == F.MODEL_FEATURES
    assert not [c for c in feats if c in F.PRICING or F.is_leakage(c)]


def test_unseen_category_becomes_missing():
    feats = ["dti", "addr_state"]
    dev = pd.DataFrame({"dti": [10.0, 20.0], "addr_state": ["CA", "NY"]})
    oot = pd.DataFrame({"dti": [15.0, 5.0], "addr_state": ["ND", "CA"]})
    X_dev, cats = prepare_frame(dev, feats)
    X_oot, _ = prepare_frame(oot, feats, cats)
    assert list(X_oot.addr_state.cat.categories) == ["CA", "NY"]
    assert pd.isna(X_oot.addr_state.iloc[0]) and X_oot.addr_state.iloc[1] == "CA"
    assert X_oot.addr_state.cat.codes.tolist() == [-1, 0]
    assert np.issubdtype(X_oot.dti.dtype, np.floating)
