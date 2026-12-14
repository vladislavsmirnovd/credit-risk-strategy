"""Stage 5: LightGBM challenger on the same application features as the scorecard (raw values, no WoE).

Time discipline: trees are grown on 2012–13 and early stopping is decided on 2014 (time-based
validation fold). The final challenger is refit on the full development sample (2012–14) with that
number of trees, so it sees the same data as the scorecard. 2015 is used only for evaluation.
"""
from __future__ import annotations

import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import features as F
from src import metrics as M
from src.common import CFG, RANDOM_SEED, connect, figures_dir, loans_parquet, path, run_sql, tables_dir
from src.plotting import SERIES, TEXT_2, caption, plt
from src.scorecard import load_model_input, model_path, pd_to_score, scored_path

CH = CFG["challenger"]


def challenger_scored_path():
    return path("processed_dir") / "challenger_scored.parquet"


def challenger_features() -> list[str]:
    feats = list(F.MODEL_FEATURES)
    bad = [c for c in feats if F.is_leakage(c) or c in F.PRICING]
    if bad:
        raise ValueError(f"leakage / pricing in challenger features: {bad}")
    return feats


def prepare_frame(df: pd.DataFrame, feats: list[str], categories: dict[str, list] | None = None
                  ) -> tuple[pd.DataFrame, dict[str, list]]:
    """Raw features for LightGBM. Categorical levels are fixed on the development sample; a level
    unseen there becomes missing (NaN), the same 'no information' treatment as WoE 0 in the scorecard."""
    X = df[feats].copy()
    if categories is None:
        categories = {c: sorted(X[c].dropna().unique().tolist()) for c in F.CATEGORICAL if c in feats}
    for c in [c for c in F.CATEGORICAL if c in feats]:
        X[c] = pd.Categorical(X[c], categories=categories[c])
    for c in feats:
        if c not in F.CATEGORICAL:
            X[c] = X[c].astype(float)
    return X, categories


def _params(n_estimators: int) -> dict:
    return dict(objective="binary", learning_rate=CH["learning_rate"], num_leaves=CH["num_leaves"],
                min_child_samples=CH["min_child_samples"], n_estimators=n_estimators,
                subsample=1.0, colsample_bytree=1.0, random_state=RANDOM_SEED, deterministic=True,
                force_row_wise=True, n_jobs=8, verbose=-1)


def fit_challenger(dev: pd.DataFrame, oot: pd.DataFrame, feats: list[str], label: str) -> dict:
    """Early stopping with trees grown on 2012–13 and logloss checked on 2014, then a refit on all of
    2012–14 with the chosen number of trees. Returns predictions and the fitted final model."""
    X_dev, cats = prepare_frame(dev, feats)
    X_oot, _ = prepare_frame(oot, feats, cats)
    tr = dev["issue_year"] < CH["valid_year"]
    va = dev["issue_year"] == CH["valid_year"]
    es = lgb.LGBMClassifier(**_params(CH["n_estimators"]))
    es.fit(X_dev[tr], dev.bad[tr], eval_X=(X_dev[va],), eval_y=(dev.bad[va],), eval_metric=["binary_logloss", "auc"],
           callbacks=[lgb.early_stopping(CH["early_stopping_rounds"], first_metric_only=True, verbose=False)])
    best = int(es.best_iteration_)
    p_va = es.predict_proba(X_dev[va], num_iteration=best)[:, 1]
    final = lgb.LGBMClassifier(**_params(best))
    final.fit(X_dev, dev.bad)
    print(f"[challenger] {label}: {len(feats)} features, best iteration {best} on {CH['valid_year']} logloss "
          f"(validation Gini {M.gini(dev.bad[va], p_va):.4f})")
    return {"best": best, "model": final,
            "p_dev": final.predict_proba(X_dev)[:, 1], "p_oot": final.predict_proba(X_oot)[:, 1],
            "p_oot_no_refit": es.predict_proba(X_oot, num_iteration=best)[:, 1]}


def run_challenger() -> None:
    feats = challenger_features()
    df = load_model_input()
    dev = df[df["sample"] == "dev"].reset_index(drop=True)
    oot = df[df["sample"] == "oot"].reset_index(drop=True)
    for c in F.CATEGORICAL:
        unseen = sorted(set(oot[c].dropna()) - set(dev[c].dropna()))
        if unseen:
            print(f"[challenger] {c}: levels unseen in dev, treated as missing: "
                  f"{unseen} ({int(oot[c].isin(unseen).sum())} OOT loans)")
    tr = dev["issue_year"] < CH["valid_year"]
    print(f"[challenger] train 2012–13 n={tr.sum():,} | early-stopping fold {CH['valid_year']} "
          f"n={(~tr).sum():,} | OOT 2015 n={len(oot):,}")

    # 1–2. main challenger on all 20 application features
    main = fit_challenger(dev, oot, feats, "main (20 raw features)")
    best, final = main["best"], main["model"]
    p_dev, p_oot, p_oot_es = main["p_dev"], main["p_oot"], main["p_oot_no_refit"]

    # ablations: where does the lift come from?
    with open(model_path(), "rb") as f:
        sc_vars = pickle.load(f)["variables"]
    ab_state = fit_challenger(dev, oot, [c for c in feats if c != "addr_state"], "ablation: without addr_state")
    ab_sc = fit_challenger(dev, oot, sc_vars, "ablation: scorecard's 9 variables, raw")

    # 3. scorecard PDs for the same loans
    sc = pd.read_parquet(scored_path(), columns=["id", "pd"]).rename(columns={"pd": "pd_scorecard"})
    oot_s = oot[["id", "bad"]].merge(sc, on="id", how="left", validate="1:1")
    dev_s = dev[["id", "bad"]].merge(sc, on="id", how="left", validate="1:1")
    if oot_s.pd_scorecard.isna().any() or dev_s.pd_scorecard.isna().any():
        raise ValueError("scored.parquet does not cover the modelling sample: rerun the scorecard stage")

    rows = []
    for model, sample, y, p in [
        ("scorecard", "dev", dev_s.bad, dev_s.pd_scorecard),
        ("challenger", "dev", dev.bad, p_dev),
        ("scorecard", "oot", oot_s.bad, oot_s.pd_scorecard),
        ("challenger", "oot", oot.bad, p_oot),
        ("challenger (2012–13 fit, no refit)", "oot", oot.bad, p_oot_es),
        ("challenger without addr_state", "oot", oot.bad, ab_state["p_oot"]),
        ("challenger on scorecard's 9 variables", "oot", oot.bad, ab_sc["p_oot"]),
    ]:
        rows.append({"model": model, "sample": sample, **M.summary(y, p)})
    perf = pd.DataFrame(rows)

    cal = pd.concat([M.calibration_by_decile(oot_s.bad, oot_s.pd_scorecard).assign(model="scorecard"),
                     M.calibration_by_decile(oot.bad, p_oot).assign(model="challenger")], ignore_index=True)
    mean_abs_gap = cal.groupby("model").gap_pp.apply(lambda g: g.abs().mean())
    perf["calib_mean_abs_gap_pp"] = [np.nan, np.nan, mean_abs_gap["scorecard"], mean_abs_gap["challenger"], np.nan, np.nan, np.nan]

    # 4. paired bootstrap of the OOT Gini difference
    boot = M.bootstrap_gini(oot.bad, p_oot, oot_s.pd_scorecard, ab_state["p_oot"], ab_sc["p_oot"],
                            n_boot=CFG["n_bootstrap"])
    diff = boot[:, 0] - boot[:, 1]
    np.save(path("processed_dir") / "boot_gini_diff_oot.npy", diff)
    d_obs = M.gini(oot.bad, p_oot) - M.gini(oot_s.bad, oot_s.pd_scorecard)
    lo, hi = M.interval(diff)
    ch_lo, ch_hi = M.interval(boot[:, 0])
    sc_lo, sc_hi = M.interval(boot[:, 1])
    perf["gini_ci_low"] = [np.nan, np.nan, sc_lo, ch_lo, np.nan, M.interval(boot[:, 2])[0], M.interval(boot[:, 3])[0]]
    perf["gini_ci_high"] = [np.nan, np.nan, sc_hi, ch_hi, np.nan, M.interval(boot[:, 2])[1], M.interval(boot[:, 3])[1]]
    # lift decomposition vs the scorecard (paired, same resamples)
    lift = pd.DataFrame([
        {"comparison": name, "ci_low": M.interval(d)[0],
         "ci_high": M.interval(d)[1]}
        for name, d in [
            ("challenger − scorecard", boot[:, 0] - boot[:, 1]),
            ("same 9 variables in LightGBM − scorecard (model form)", boot[:, 3] - boot[:, 1]),
            ("challenger − challenger on 9 variables (extra features)", boot[:, 0] - boot[:, 3]),
            ("challenger − challenger without addr_state (addr_state)", boot[:, 0] - boot[:, 2]),
        ]])
    g = {"ch": M.gini(oot.bad, p_oot), "sc": M.gini(oot_s.bad, oot_s.pd_scorecard),
         "nostate": M.gini(oot.bad, ab_state["p_oot"]), "nine": M.gini(oot.bad, ab_sc["p_oot"])}
    lift["gini_diff"] = [g["ch"] - g["sc"], g["nine"] - g["sc"], g["ch"] - g["nine"], g["ch"] - g["nostate"]]

    ci_excludes_zero = lo > 0 or hi < 0
    calib_no_worse = (perf.loc[3, "brier"] <= perf.loc[2, "brier"]
                      and mean_abs_gap["challenger"] <= mean_abs_gap["scorecard"])
    replace = ci_excludes_zero and d_obs > 0 and calib_no_worse
    decision = pd.DataFrame([{
        "gini_diff_challenger_minus_scorecard": d_obs, "ci_low": lo, "ci_high": hi,
        "share_of_resamples_challenger_better": float((diff > 0).mean()),
        "ci_excludes_zero": ci_excludes_zero, "calibration_no_worse": calib_no_worse,
        "best_iteration": best, "replace_scorecard": replace}])

    imp = pd.DataFrame({"feature": feats,
                        "gain": final.booster_.feature_importance("gain"),
                        "splits": final.booster_.feature_importance("split")})
    imp["gain_share"] = imp.gain / imp.gain.sum()
    imp = imp.sort_values("gain", ascending=False)

    perf.to_csv(tables_dir() / "05_performance.csv", index=False)
    cal.to_csv(tables_dir() / "05_calibration_by_decile.csv", index=False)
    decision.to_csv(tables_dir() / "05_gini_difference.csv", index=False)
    imp.to_csv(tables_dir() / "05_feature_importance.csv", index=False)
    lift.to_csv(tables_dir() / "05_lift_decomposition.csv", index=False)
    # challenger PD on the same points scale as the scorecard; deciles cut on dev (1 = riskiest)
    ch = pd.DataFrame({"id": pd.concat([dev.id, oot.id], ignore_index=True),
                       "pd_challenger": np.concatenate([p_dev, p_oot])})
    ch["score_challenger"] = pd_to_score(ch.pd_challenger.to_numpy())
    cuts = np.quantile(pd_to_score(p_dev), np.linspace(0, 1, 11)[1:-1])
    ch["score_decile_challenger"] = np.searchsorted(cuts, ch.score_challenger, side="right") + 1
    ch.to_parquet(challenger_scored_path(), index=False)

    print("\n[challenger] Performance (scorecard vs challenger)")
    print(perf.round(4).to_string(index=False))
    print("\n[challenger] OOT calibration by PD decile")
    print(cal.round(4).to_string(index=False))
    print("\n[challenger] Feature importance (gain share)")
    print(imp[["feature", "gain_share", "splits"]].round(4).to_string(index=False))
    print("\n[challenger] Where the OOT Gini lift comes from (paired bootstrap 95% CI)")
    print(lift.round(4).to_string(index=False))
    print(f"\n[challenger] OOT Gini difference challenger − scorecard: {d_obs:+.4f}, "
          f"95% paired bootstrap CI [{lo:+.4f}, {hi:+.4f}] ({CFG['n_bootstrap']} resamples); "
          f"challenger better in {(diff > 0).mean():.1%} of resamples")
    print(f"[challenger] rule: replace only if CI excludes zero and calibration no worse -> "
          f"CI excludes zero={ci_excludes_zero}, calibration no worse={calib_no_worse} -> "
          f"{'REPLACE' if replace else 'KEEP SCORECARD'}")

    lti = run_sql(connect(), "05_loan_to_income.sql", loans=loans_parquet()).df()
    lti.to_csv(tables_dir() / "05_loan_to_income.csv", index=False)
    print("\n[challenger] Diagnostic: dev bad rate by quintile of loan amount vs loan-to-income")
    print(lti.round(4).to_string(index=False))

    _plot_comparison(diff, d_obs, lo, hi, cal)
    _plot_importance(imp)


def _plot_comparison(diff, d_obs, lo, hi, cal) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1]})
    a1.hist(diff, bins=40, color=SERIES[0], alpha=0.85)
    a1.axvline(0, color=TEXT_2, linewidth=1, linestyle="--")
    a1.axvspan(lo, hi, color=SERIES[0], alpha=0.12)
    a1.axvline(d_obs, color="#191919", linewidth=1.5)
    a1.set_title("OOT Gini difference, challenger − scorecard")
    a1.set_xlabel("Gini difference (1,000 paired bootstrap resamples of 2015)")
    a1.set_ylabel("Resamples")
    ymax = a1.get_ylim()[1]
    a1.text(d_obs, ymax * 0.97, f"  observed {d_obs:+.3f}\n  95% CI [{lo:+.3f}, {hi:+.3f}]",
            va="top", fontsize=8, color="#191919")
    a1.set_xlim(min(0, diff.min()) - 0.003, max(diff.max(), d_obs) + 0.02)

    for i, (m, label) in enumerate([("scorecard", "Scorecard"), ("challenger", "LightGBM challenger")]):
        c = cal[cal.model == m]
        a2.plot(c.predicted_pd * 100, c.actual_bad_rate * 100, color=SERIES[i], marker="o", markersize=5, label=label)
    mx = max(cal.predicted_pd.max(), cal.actual_bad_rate.max()) * 100 * 1.08
    a2.plot([0, mx], [0, mx], color="#c4c4c4", linewidth=1, linestyle="--", label="Perfect calibration")
    a2.set_xlim(0, mx)
    a2.set_ylim(0, mx)
    a2.set_aspect("equal")
    a2.set_xlabel("Predicted PD, % (decile mean)")
    a2.set_ylabel("Actual bad rate, %")
    a2.set_title("Calibration by PD decile, OOT 2015")
    a2.legend(loc="upper left")
    caption(fig, "Both fitted on 2012–14 only from the same 20 candidate features (the scorecard keeps 9); "
                 "no int_rate / grade. Shaded band = 95% interval.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "05_challenger_vs_scorecard.png")
    plt.close(fig)


def _plot_importance(imp: pd.DataFrame) -> None:
    t = imp.sort_values("gain_share")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(t.feature, t.gain_share * 100, color=SERIES[1], height=0.7)
    for y, v in enumerate(t.gain_share * 100):
        ax.text(v + 0.3, y, f"{v:.1f}%", va="center", fontsize=7, color=TEXT_2)
    ax.set_xlabel("Share of total split gain, %")
    ax.set_title("LightGBM challenger: feature importance")
    ax.set_xlim(0, t.gain_share.max() * 100 * 1.15)
    ax.grid(axis="y", visible=False)
    caption(fig, "Gain on the final model (refit on 2012–14). Gain overstates many-level categoricals: "
                 "dropping addr_state costs only 0.002 OOT Gini.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "05_feature_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    run_challenger()
