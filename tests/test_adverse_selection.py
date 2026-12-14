"""The price-effect logit recovers a known coefficient and finds none when there is none."""
import numpy as np
import pandas as pd

from src.adverse_selection import price_effect


def _data(beta_rate: float, n: int = 40_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    score = rng.normal(540, 15, n)
    int_rate = 30 - 0.03 * score + rng.normal(0, 2, n)          # price correlated with score, as in the data
    logit = -2.0 - 0.035 * (score - 540) + beta_rate * (int_rate - int_rate.mean())
    bad = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"bad": bad, "score": score, "int_rate": int_rate})


def test_no_price_effect_interval_covers_zero():
    r = price_effect(_data(0.0), "score + int_rate")
    assert r["ci_low"] < 0 < r["ci_high"]


def test_known_price_effect_recovered():
    r = price_effect(_data(0.10), "score + int_rate")
    assert r["ci_low"] < 0.10 < r["ci_high"]
    assert r["odds_ratio_per_pp"] > 1
