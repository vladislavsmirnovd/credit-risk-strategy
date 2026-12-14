"""Stage 8: does a higher price predict default among borrowers with the same score?

1. Within each score decile, split loans into int_rate terciles and compare bad rates (SQL).
2. Logistic regression bad ~ score + int_rate on the development sample (2012–14); the int_rate coefficient
   with a 95% Wald interval, its odds ratio per 1 pp and the average marginal effect in pp of bad rate.
   Robustness: score deciles as dummies (non-linear control), issue-year effects, and sub-grade + issue-quarter
   effects (only the price changes Lending Club made to the same sub-grade over time are left).
   2015 re-estimates the main specification as a check only; nothing is chosen on it.

A positive coefficient at equal score is consistent with adverse selection (riskier people accept expensive
credit), moral hazard (a higher payment causes default) or Lending Club knowing more than our score
(its grade uses information we do not have). Observational data cannot separate these; a pricing A/B test could.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.challenger import challenger_scored_path
from src.common import CFG, connect, figures_dir, loans_parquet, path, render_sql, run_sql, tables_dir
from src.plotting import SERIES, TEXT, TEXT_2, caption, plt
from src.scorecard import scored_path

AS = CFG["adverse_selection"]
MODELS = {"scorecard": "Scorecard", "challenger": "LightGBM"}
RAMP = ["#84b9f3", "#257de0", "#0f4a96"]  # ordinal blue ramp: cheapest → dearest third of rates
GROUP_LABELS = {1: "cheapest third of rates", 2: "middle third", 3: "dearest third"}

SPECS = {
    "main": ("score + int_rate", "Score (linear) + rate"),
    "decile_dummies": ("C(decile) + int_rate", "Score deciles as dummies + rate"),
    "year_effects": ("score + int_rate + C(issue_year)", "+ issue-year effects"),
    "within_sub_grade": ("score + int_rate + C(sub_grade) + C(issue_quarter)",
                         "+ sub-grade and issue-quarter effects"),
}


def adverse_input_path():
    return path("processed_dir") / "adverse_input.parquet"


def price_effect(df: pd.DataFrame, rhs: str) -> dict:
    """Logit bad ~ rhs; int_rate coefficient (per 1 pp of annual rate) with a 95% Wald interval."""
    res = smf.logit(f"bad ~ {rhs}", data=df).fit(disp=False, maxiter=200)
    b, se = res.params["int_rate"], res.bse["int_rate"]
    lo, hi = res.conf_int().loc["int_rate"]
    # average marginal effect: mean of p(1−p) times the coefficient (statsmodels' get_margeff needs ~8 GB here)
    p = res.predict()
    dens = float(np.mean(p * (1 - p)))
    out = {"n": int(res.nobs), "coef_int_rate": b, "se": se, "ci_low": lo, "ci_high": hi,
           "odds_ratio_per_pp": np.exp(b), "or_ci_low": np.exp(lo), "or_ci_high": np.exp(hi),
           "ame_pp_per_pp": dens * b * 100, "ame_ci_low": dens * lo * 100, "ame_ci_high": dens * hi * 100,
           "pseudo_r2": res.prsquared}
    if "score" in res.params:
        out["coef_score_per_20pts"] = res.params["score"] * 20
    return out


def _frame(d: pd.DataFrame, model: str) -> pd.DataFrame:
    f = d[["bad", "int_rate", "sub_grade", "issue_year", "issue_quarter", "sample"]].copy()
    f["bad"] = f["bad"].astype(int)
    f["score"] = d[f"score_{model}"]
    f["decile"] = d[f"decile_{model}"]
    f["issue_quarter"] = f["issue_quarter"].astype(str)
    return f


def run_adverse_selection() -> None:
    con = connect()
    inp = adverse_input_path()
    con.execute(f"COPY ({run_sql_text('08_adverse_input.sql')}) TO '{inp}' (FORMAT PARQUET)")
    d = pd.read_parquet(inp)
    print(f"[adverse] input: {len(d):,} loans ({(d['sample'] == 'dev').sum():,} dev, {(d['sample'] == 'oot').sum():,} OOT)")

    # 1. bad rate by score decile × rate tercile (SQL)
    grid = pd.concat([run_sql(con, "08b_bad_rate_by_decile_tercile.sql", input=inp, model=m,
                              decile=f"decile_{m}", score=f"score_{m}", n_groups=AS["n_rate_groups"]).df()
                      for m in MODELS], ignore_index=True)
    grid.to_csv(tables_dir() / "08_bad_rate_by_decile_and_rate.csv", index=False)

    w = grid.pivot_table(index=["model", "sample", "decile"], columns="rate_tercile",
                         values=["bad_rate", "mean_int_rate", "n"])
    hi, lo = AS["n_rate_groups"], 1
    gap = pd.DataFrame({
        "bad_rate_gap_pp": (w[("bad_rate", hi)] - w[("bad_rate", lo)]) * 100,
        "rate_gap_pp": w[("mean_int_rate", hi)] - w[("mean_int_rate", lo)],
        "n": w["n"].sum(axis=1)}).reset_index()
    summary = (gap.assign(wg=lambda x: x.bad_rate_gap_pp * x.n, wr=lambda x: x.rate_gap_pp * x.n)
               .groupby(["model", "sample"])
               .agg(n=("n", "sum"), wg=("wg", "sum"), wr=("wr", "sum"),
                    deciles_with_positive_gap=("bad_rate_gap_pp", lambda s: int((s > 0).sum())))
               .assign(mean_bad_rate_gap_pp=lambda x: x.wg / x.n, mean_rate_gap_pp=lambda x: x.wr / x.n)
               .drop(columns=["wg", "wr"]).reset_index())
    gap.to_csv(tables_dir() / "08_tercile_gap_by_decile.csv", index=False)
    summary.to_csv(tables_dir() / "08_tercile_gap_summary.csv", index=False)
    print("\n[adverse] Dearest vs cheapest third of rates inside each score decile (loan-weighted mean over deciles)")
    print(summary.round(2).to_string(index=False))

    # 2. logit bad ~ score + int_rate (dev), robustness specs, OOT replication
    rows = []
    for m in MODELS:
        f = _frame(d, m)
        dev, oot = f[f["sample"] == AS["fit_sample"]], f[f["sample"] == "oot"]
        rows.append({"model": m, "sample": "dev", "spec": "rate_only", "formula": "bad ~ int_rate",
                     **price_effect(dev, "int_rate")})
        for spec, (rhs, _) in SPECS.items():
            rows.append({"model": m, "sample": "dev", "spec": spec, "formula": f"bad ~ {rhs}",
                         **price_effect(dev, rhs)})
        rows.append({"model": m, "sample": "oot", "spec": "main", "formula": "bad ~ score + int_rate",
                     **price_effect(oot, SPECS["main"][0])})
    coef = pd.DataFrame(rows)
    coef.to_csv(tables_dir() / "08_price_coefficient.csv", index=False)
    print("\n[adverse] int_rate coefficient (log-odds per 1 pp of annual rate), 95% Wald interval; AME in pp of bad rate")
    show = ["model", "sample", "spec", "coef_int_rate", "ci_low", "ci_high", "odds_ratio_per_pp",
            "ame_pp_per_pp", "ame_ci_low", "ame_ci_high", "coef_score_per_20pts"]
    print(coef[show].round(4).to_string(index=False))

    # how much of the rate is explained by our score (context for the interpretation)
    corr = pd.DataFrame([{"model": m, "sample": s,
                          "corr_score_rate": d.loc[d["sample"] == s, [f"score_{m}", "int_rate"]].corr().iloc[0, 1]}
                         for m in MODELS for s in ("dev", "oot")])
    corr.to_csv(tables_dir() / "08_score_rate_correlation.csv", index=False)
    print("\n[adverse] correlation of score with int_rate")
    print(corr.round(3).to_string(index=False))

    _plot_grid(grid, coef)
    _plot_coefficients(coef)


def run_sql_text(name: str) -> str:
    return render_sql(name, loans=loans_parquet(), scored=scored_path(), challenger=challenger_scored_path())


def _plot_grid(grid: pd.DataFrame, coef: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, (m, label) in zip(axes, MODELS.items()):
        g = grid[(grid.model == m) & (grid["sample"] == AS["fit_sample"])]
        for t in range(1, AS["n_rate_groups"] + 1):
            s = g[g.rate_tercile == t].sort_values("decile")
            ax.plot(s.decile, s.bad_rate * 100, color=RAMP[t - 1], marker="o", markersize=4,
                    label=GROUP_LABELS.get(t, f"group {t}"))
        c = coef[(coef.model == m) & (coef["sample"] == "dev") & (coef.spec == "main")].iloc[0]
        ax.text(0.98, 0.97, f"bad ~ score + rate: +1 pp of rate → odds ×{c.odds_ratio_per_pp:.3f}\n"
                            f"[{c.or_ci_low:.3f}, {c.or_ci_high:.3f}], ≈ +{c.ame_pp_per_pp:.2f} pp bad rate",
                ha="right", va="top", transform=ax.transAxes, fontsize=8, color=TEXT)
        ax.set_title(label)
        ax.set_xlabel("Score decile (1 = riskiest, 10 = safest)")
        ax.set_xticks(range(1, 11))
    axes[0].set_ylabel("Bad rate, %")
    axes[0].legend(loc="lower left", title="Inside each decile:", title_fontsize=8)
    fig.suptitle("Bad rate by score decile and int_rate tercile, 2012–14", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=TEXT)
    caption(fig, "Terciles are formed inside each decile, so lines compare loans with almost the same score. "
                 "Rate never enters either model. 95% Wald interval for the odds ratio.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "08_bad_rate_by_decile_and_rate.png")
    plt.close(fig)


def _plot_coefficients(coef: pd.DataFrame) -> None:
    order = [("dev", "rate_only", "Rate alone (no score)"),
             *[("dev", k, v[1]) for k, v in SPECS.items()],
             ("oot", "main", "Score + rate, re-estimated on 2015")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(order))[::-1]
    for i, (m, label) in enumerate(MODELS.items()):
        for yy, (smp, spec, _) in zip(y, order):
            r = coef[(coef.model == m) & (coef["sample"] == smp) & (coef.spec == spec)].iloc[0]
            off = 0.15 if i == 0 else -0.15
            ax.errorbar(r.odds_ratio_per_pp, yy + off,
                        xerr=[[r.odds_ratio_per_pp - r.or_ci_low], [r.or_ci_high - r.odds_ratio_per_pp]],
                        fmt="o", color=SERIES[i], markersize=5, capsize=3, label=label if yy == y[0] else None)
    ax.axvline(1, color=TEXT_2, linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([o[2] for o in order])
    ax.set_xlabel("Odds ratio of default per +1 pp of int_rate (95% interval)")
    ax.set_title("Price effect at equal score, by specification")
    ax.legend(loc="center left")
    caption(fig, "Fitted on 2012–14 unless stated. 1.00 = no price effect. The last specification keeps only "
                 "price changes Lending Club made to the same sub-grade over time.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "08_price_coefficient.png")
    plt.close(fig)
