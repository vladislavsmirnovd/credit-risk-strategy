"""Scorecard scaling and variable selection on hand-made examples."""
import numpy as np
import pandas as pd
import pytest

from src.scorecard import correlation_filter, pd_to_score, score_to_pd


def test_base_points_at_base_odds():
    # odds good:bad 50:1 -> PD = 1/51 -> 600 points
    assert pd_to_score(np.array([1 / 51]))[0] == pytest.approx(600.0)


def test_pdo_doubles_odds():
    # odds 100:1 -> 620 points; odds 25:1 -> 580 points
    assert pd_to_score(np.array([1 / 101]))[0] == pytest.approx(620.0)
    assert pd_to_score(np.array([1 / 26]))[0] == pytest.approx(580.0)


def test_score_to_pd_inverts():
    p = np.array([0.01, 0.1, 0.3, 0.7])
    assert np.allclose(score_to_pd(pd_to_score(p)), p)


def test_correlation_filter_keeps_higher_iv():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    woe = pd.DataFrame({"a": a, "a_copy": a + rng.normal(scale=0.01, size=500), "b": rng.normal(size=500)})
    iv = pd.Series({"a": 0.10, "a_copy": 0.12, "b": 0.05})
    kept, dropped = correlation_filter(woe, iv, 0.7)
    assert kept == ["a_copy", "b"]
    assert dropped[0]["variable"] == "a"
