"""Stage 4: PD scorecard — optimal WoE binning, IV / correlation selection, logistic regression,
points scaling, and validation on development (2012–14) and out-of-time (2015) samples."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import statsmodels.api as sm
from optbinning import BinningProcess

from src import features as F
from src import metrics as M
from src.common import CFG, RANDOM_SEED, connect, figures_dir, loans_parquet, path, run_sql, tables_dir
from src.plotting import SERIES, TEXT, TEXT_2, caption, plt

SC = CFG["scorecard"]
FACTOR = SC["pdo"] / np.log(2)
OFFSET = SC["base_points"] - FACTOR * np.log(SC["base_odds"])


# ---------- data ----------

def load_model_input() -> pd.DataFrame:
    con = connect()
    return run_sql(con, "04_model_input.sql", loans=loans_parquet()).df()


def scored_path():
    return path("processed_dir") / "scored.parquet"


def model_path():
    return path("processed_dir") / "scorecard_model.pkl"


# ---------- scaling ----------

def pd_to_score(pd_: np.ndarray) -> np.ndarray:
    """Score = offset + factor · ln(good:bad odds). 600 points at 50:1, +20 points doubles the odds."""
    pd_ = np.clip(pd_, 1e-9, 1 - 1e-9)
    return OFFSET + FACTOR * np.log((1 - pd_) / pd_)


def score_to_pd(score: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp((np.asarray(score) - OFFSET) / FACTOR))


# ---------- selection ----------

def correlation_filter(woe: pd.DataFrame, iv: pd.Series, max_corr: float) -> tuple[list[str], list[dict]]:
    """Greedy: walk variables by IV (high first); keep one unless |corr(WoE)| > max_corr with a kept one."""
    corr = woe.corr().abs()
    kept, dropped = [], []
    for v in iv.sort_values(ascending=False).index:
        clash = [k for k in kept if corr.loc[v, k] > max_corr]
        if clash:
            dropped.append({"variable": v, "reason": f"|corr WoE| {corr.loc[v, clash[0]]:.2f} with {clash[0]}"})
        else:
            kept.append(v)
    return kept, dropped


def fit_logit(woe: pd.DataFrame, y: pd.Series, variables: list[str]) -> tuple[sm.discrete.discrete_model.BinaryResultsWrapper, list[dict]]:
    """Logistic regression on WoE. WoE = ln(good share / bad share), so every coefficient must be
    negative; a positive one means multicollinearity flipped it: drop that variable and refit."""
    variables = list(variables)
    dropped = []
    while True:
        X = sm.add_constant(woe[variables])
        res = sm.Logit(y, X).fit(disp=0, maxiter=200)
        wrong = res.params.drop("const")
        wrong = wrong[wrong > 0]
        if wrong.empty:
            return res, dropped
        v = wrong.idxmax()
        dropped.append({"variable": v, "reason": f"positive coefficient {wrong[v]:.3f} (sign flip)"})
        variables.remove(v)


# ---------- stage ----------

def run_scorecard() -> None:
    df = load_model_input()
    feats = F.MODEL_FEATURES
    assert not [c for c in feats if F.is_leakage(c) or c in F.PRICING], "leakage / pricing in features"
    dev = df[df["sample"] == "dev"].reset_index(drop=True)
    oot = df[df["sample"] == "oot"].reset_index(drop=True)
    print(f"[scorecard] dev n={len(dev):,} bad={dev.bad.mean():.2%} | oot n={len(oot):,} bad={oot.bad.mean():.2%}")
    print(f"[scorecard] candidate features ({len(feats)}): {feats}")

    # 1. optimal binning on dev
    fit_params = {v: {"monotonic_trend": F.MONOTONIC_TREND.get(v, "auto_asc_desc")}
                  for v in feats if v not in F.CATEGORICAL}
    # Missing values must get the WoE of their own "Missing" bin (optbinning's default is WoE = 0).
    transform_params = {v: {"metric_missing": "empirical", "metric_special": "empirical"} for v in feats}
    bp = BinningProcess(variable_names=feats, categorical_variables=F.CATEGORICAL,
                        binning_fit_params=fit_params, binning_transform_params=transform_params,
                        min_prebin_size=0.02, n_jobs=8)
    bp.fit(dev[feats], dev["bad"])
    summ = bp.summary().set_index("name")
    iv = summ["iv"].astype(float)

    # 2. IV threshold, then WoE correlation filter
    passing = iv[iv >= SC["min_iv"]]
    woe_dev = pd.DataFrame(bp.transform(dev[feats], metric="woe"), columns=feats)
    kept, corr_dropped = correlation_filter(woe_dev[passing.index], passing, SC["max_woe_corr"])

    # 3. logistic regression on dev WoE
    res, sign_dropped = fit_logit(woe_dev, dev["bad"], kept)
    final_vars = [v for v in res.params.index if v != "const"]
    assert not [v for v in final_vars if F.is_leakage(v) or v in F.PRICING]

    iv_table = pd.DataFrame({"variable": iv.index, "iv": iv.values, "n_bins": summ["n_bins"].values})
    reasons = {d["variable"]: d["reason"] for d in corr_dropped + sign_dropped}
    iv_table["status"] = [
        "selected" if v in final_vars else (f"IV < {SC['min_iv']}" if iv[v] < SC["min_iv"] else reasons.get(v, "?"))
        for v in iv_table.variable]
    iv_table = iv_table.sort_values("iv", ascending=False)
    iv_table.to_csv(tables_dir() / "04_iv_table.csv", index=False)
    print("\n[scorecard] IV table")
    print(iv_table.round(4).to_string(index=False))

    coefs = pd.DataFrame({"coef": res.params, "std_err": res.bse, "p_value": res.pvalues})
    coefs.to_csv(tables_dir() / "04_logit_coefficients.csv")
    print("\n[scorecard] Logistic regression on WoE (dev)")
    print(coefs.round(4).to_string())

    # 4. points table
    card = build_points_table(bp, res, final_vars)
    card.to_csv(tables_dir() / "04_scorecard_table.csv", index=False)
    print(f"\n[scorecard] Scorecard: {len(final_vars)} variables, {len(card)} bins; "
          f"factor={FACTOR:.3f}, offset={OFFSET:.3f}")

    # 5. score both samples; check points table reproduces the score
    out = {}
    for name, d in [("dev", dev), ("oot", oot)]:
        woe = pd.DataFrame(bp.transform(d[feats], metric="woe"), columns=feats)[final_vars]
        p = np.asarray(res.predict(sm.add_constant(woe, has_constant="add")))
        score = pd_to_score(p)
        bins = pd.DataFrame(bp.transform(d[feats], metric="indices"), columns=feats)[final_vars]
        unknown = {v: int((bins[v] == -1).sum()) for v in final_vars if (bins[v] == -1).any()}
        if unknown:
            print(f"[scorecard] {name}: loans with a category unseen in dev (scored at WoE 0): {unknown}")
        pts = points_from_table(bins, final_vars, card)
        gap = np.abs(pts - score).max()
        if not np.isfinite(gap) or gap > 1e-6:
            raise ValueError(f"Points table does not reproduce score on {name} (max gap {gap})")
        out[name] = d[["id", "sample", "issue_year", "issue_quarter", "bad"]].assign(pd=p, score=score).join(
            bins.add_prefix("bin_"))

    # dev score deciles (cut points reused by stability, NPV and adverse selection)
    cuts = np.quantile(out["dev"].score, np.linspace(0, 1, 11)[1:-1])
    pd.DataFrame({"decile_upper_bound": list(cuts) + [np.inf]}, index=pd.RangeIndex(1, 11, name="score_decile")
                 ).to_csv(tables_dir() / "04_score_decile_cutpoints.csv")
    scored = pd.concat([out["dev"], out["oot"]], ignore_index=True)
    scored["score_decile"] = np.searchsorted(cuts, scored.score, side="right") + 1   # 1 = lowest score = riskiest
    scored.to_parquet(scored_path(), index=False)
    with open(model_path(), "wb") as f:
        pickle.dump({"binning_process": bp, "logit_params": res.params, "variables": final_vars,
                     "features": feats, "factor": FACTOR, "offset": OFFSET}, f)

    # 6. metrics
    rows, cal = [], []
    for name in ["dev", "oot"]:
        s = M.summary(out[name].bad, out[name].pd)
        rows.append({"sample": name, **s})
        c = M.calibration_by_decile(out[name].bad, out[name].pd)
        cal.append(c.assign(sample=name))
    boot = M.bootstrap_gini(out["oot"].bad, out["oot"].pd, n_boot=CFG["n_bootstrap"])[:, 0]
    lo, hi = M.interval(boot)
    np.save(path("processed_dir") / "boot_gini_scorecard_oot.npy", boot)
    perf = pd.DataFrame(rows)
    perf["gini_ci_low"] = [np.nan, lo]
    perf["gini_ci_high"] = [np.nan, hi]
    perf.to_csv(tables_dir() / "04_performance.csv", index=False)
    cal = pd.concat(cal, ignore_index=True)
    cal.to_csv(tables_dir() / "04_calibration_by_decile.csv", index=False)
    print("\n[scorecard] Performance")
    print(perf.round(4).to_string(index=False))
    print(f"[scorecard] OOT Gini {perf.gini.iloc[1]:.4f}, 95% bootstrap CI [{lo:.4f}, {hi:.4f}] "
          f"({CFG['n_bootstrap']} resamples)")
    print("\n[scorecard] Calibration by PD decile")
    print(cal.round(4).to_string(index=False))

    _plot_iv(iv_table)
    _plot_roc(out)
    _plot_calibration(cal)
    _plot_score_distribution(out["oot"])


def build_points_table(bp: BinningProcess, res, variables: list[str]) -> pd.DataFrame:
    """points = offset/n − factor · (b_j · WoE_ij + b0/n): sums to offset + factor · ln(good odds)."""
    n = len(variables)
    b0 = res.params["const"]
    rows = []
    for v in variables:
        bt = bp.get_binned_variable(v).binning_table.build()
        bt = bt[bt.index != "Totals"]
        for idx, r in bt.iterrows():
            woe = float(r["WoE"])
            rows.append({
                "variable": v, "bin_index": int(idx), "bin": str(r["Bin"]),
                "count": int(r["Count"]), "event_rate": float(r["Event rate"]), "woe": woe,
                "coef": float(res.params[v]),
                "points": OFFSET / n - FACTOR * (res.params[v] * woe + b0 / n),
            })
        if v in F.CATEGORICAL:
            # A category never seen in development: optbinning gives it WoE 0 (average risk), index -1.
            rows.append({
                "variable": v, "bin_index": -1, "bin": "unknown category (not seen in dev)",
                "count": 0, "event_rate": np.nan, "woe": 0.0, "coef": float(res.params[v]),
                "points": OFFSET / n - FACTOR * (b0 / n),
            })
    return pd.DataFrame(rows)


def points_from_table(bins: pd.DataFrame, variables: list[str], card: pd.DataFrame) -> np.ndarray:
    """Score each loan by summing the points of its bin in the exported table. This proves the CSV
    scorecard is exactly the model. An unmapped bin gives NaN, which fails the check upstream."""
    total = np.zeros(len(bins))
    for v in variables:
        lookup = card[card.variable == v].set_index("bin_index")["points"]
        total += bins[v].map(lookup).to_numpy(dtype=float)
    return total


# ---------- plots ----------

def _plot_iv(iv_table: pd.DataFrame) -> None:
    t = iv_table.sort_values("iv")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    colors = [SERIES[0] if s == "selected" else "#c4c4c4" for s in t.status]
    ax.barh(t.variable, t.iv, color=colors, height=0.7)
    ax.axvline(SC["min_iv"], color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(SC["min_iv"], -0.9, f" IV = {SC['min_iv']}", fontsize=7, color=TEXT_2, va="bottom")
    for y, (v, s) in enumerate(zip(t.iv, t.status)):
        ax.text(max(v, SC["min_iv"]) + 0.002, y, f"{v:.3f}" + ("" if s == "selected" else f"  ({s})"),
                va="center", fontsize=7, color=TEXT_2)
    ax.set_xlabel("Information value (development sample)")
    ax.set_title("Information value by candidate feature")
    ax.set_xlim(0, t.iv.max() * 1.9)
    ax.grid(axis="y", visible=False)
    caption(fig, "Blue = in the scorecard; grey = dropped (reason in brackets). int_rate / grade excluded by design.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "04_iv_by_feature.png")
    plt.close(fig)


def _plot_roc(out: dict) -> None:
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(5, 5))
    for i, (name, label) in enumerate([("dev", "Development 2012–14"), ("oot", "Out-of-time 2015")]):
        fpr, tpr, _ = roc_curve(out[name].bad, out[name].pd)
        g = M.gini(out[name].bad, out[name].pd)
        ax.plot(fpr, tpr, color=SERIES[i], label=f"{label}  Gini {g:.3f}")
    ax.plot([0, 1], [0, 1], color="#c4c4c4", linewidth=1, linestyle="--")
    ax.set_xlabel("False positive rate (goods rejected)")
    ax.set_ylabel("True positive rate (bads rejected)")
    ax.set_title("ROC curve, scorecard")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(figures_dir() / "04_roc_curve.png")
    plt.close(fig)


def _plot_calibration(cal: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    m = max(cal.predicted_pd.max(), cal.actual_bad_rate.max()) * 100 * 1.08
    ax.plot([0, m], [0, m], color="#c4c4c4", linewidth=1, linestyle="--", label="Perfect calibration")
    for i, (name, label) in enumerate([("dev", "Development 2012–14"), ("oot", "Out-of-time 2015")]):
        c = cal[cal["sample"] == name]
        ax.plot(c.predicted_pd * 100, c.actual_bad_rate * 100, color=SERIES[i], marker="o", markersize=5, label=label)
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    ax.set_xlabel("Predicted PD, % (decile mean)")
    ax.set_ylabel("Actual bad rate, %")
    ax.set_title("Calibration by PD decile")
    ax.legend(loc="upper left")
    ax.set_aspect("equal")
    caption(fig, "Ten deciles of predicted PD within each sample. PD calibrated on 2012–14 only.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "04_calibration.png")
    plt.close(fig)


def _plot_score_distribution(oot: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(np.floor(oot.score.quantile(0.001) / 10) * 10, np.ceil(oot.score.quantile(0.999) / 10) * 10, 50)
    for i, (flag, label) in enumerate([(0, "Goods"), (1, "Bads")]):
        s = oot.score[oot.bad == flag]
        ax.hist(s, bins=bins, density=True, histtype="step", linewidth=2, color=SERIES[i],
                label=f"{label} (n={len(s):,}, mean {s.mean():.0f})")
    ax.set_xlabel("Score (600 = odds 50:1, +20 points doubles the odds)")
    ax.set_ylabel("Density")
    ax.set_title("Score distribution, goods vs bads, out-of-time 2015")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(figures_dir() / "04_score_distribution.png")
    plt.close(fig)


if __name__ == "__main__":
    run_scorecard()
