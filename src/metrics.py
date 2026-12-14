"""Model-quality metrics shared by the scorecard and the challenger."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from src.common import RANDOM_SEED


def gini(y, p) -> float:
    """Gini = 2·AUC − 1, with p = predicted probability of bad."""
    return 2.0 * roc_auc_score(y, p) - 1.0


def ks(y, p) -> float:
    """Kolmogorov–Smirnov: max distance between the cumulative score distributions of bads and goods."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def brier(y, p) -> float:
    return float(brier_score_loss(y, p))


def summary(y, p) -> dict:
    return {"n": int(len(y)), "bad_rate": float(np.mean(y)), "mean_pd": float(np.mean(p)),
            "gini": gini(y, p), "ks": ks(y, p), "brier": brier(y, p)}


def calibration_by_decile(y, p) -> pd.DataFrame:
    """Predicted vs actual bad rate by decile of predicted PD (decile 1 = lowest risk)."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["decile"] = pd.qcut(df.p.rank(method="first"), 10, labels=range(1, 11)).astype(int)
    out = df.groupby("decile").agg(n=("y", "size"), predicted_pd=("p", "mean"), actual_bad_rate=("y", "mean"))
    out["gap_pp"] = (out.predicted_pd - out.actual_bad_rate) * 100
    return out.reset_index()


def _boot_chunk(y, scores: list, seeds) -> np.ndarray:
    n = len(y)
    res = np.empty((len(seeds), len(scores)))
    for k, s in enumerate(seeds):
        idx = np.random.default_rng(s).integers(0, n, n)
        yb = y[idx]
        res[k] = [gini(yb, sc[idx]) for sc in scores]
    return res


def bootstrap_gini(y, *scores, n_boot: int = 1000, seed: int = RANDOM_SEED, n_jobs: int = 8) -> np.ndarray:
    """Paired bootstrap: each resample uses the same rows for every score. Returns (n_boot, n_scores)."""
    y = np.asarray(y)
    scores = [np.asarray(s) for s in scores]
    seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, n_boot)
    chunks = np.array_split(seeds, n_jobs)
    parts = Parallel(n_jobs=n_jobs)(delayed(_boot_chunk)(y, scores, c) for c in chunks)
    return np.vstack(parts)


def interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(values, a)), float(np.quantile(values, 1 - a))
