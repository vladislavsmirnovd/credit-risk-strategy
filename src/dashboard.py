"""Interactive dashboard: one self-contained HTML page (docs/index.html) built from the study's outputs.

The page recomputes NPV in the browser for any cost of funds, PD level, LGD and acquisition cost. To make that
exact, each model's 2015 loans are cut into 100 score bands (1% of loans each, best score first) and every band
stores its monthly cash-flow components:

  expected CF_t = (ΣM − k·Σ PD·M)·[t ≤ 36] + k·BP_t + k·(1 − LGD)·RB_t,   minus funded + n·c at t = 0
      BP_t = Σ PD·M·[t ≤ m]          (instalments paid before default, m = months to default of the loan's decile)
      RB_t = Σ PD·B_m·[t = m + 5]    (balance at default, recovered 5 months later)
  realised CF_t = Σ pay·[1 ≤ t ≤ L] + Σ net recoveries·[t = L + 5]   (same approximation as Stage 7)

k is the PD multiplier. NPV = Σ_t CF_t/(1 + r/12)^t − funded − n·c, the Stage 7 formula summed by band (the only
difference: Stage 7 caps k·PD at 1, which matters only for k > 1 on the very riskiest loans). The build checks
that the bands reproduce the Stage 7 table before writing the page.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src.common import CFG, ROOT, path, tables_dir
from src.npv import COST, DELAY, MODELS, TERM, remaining_balance, score_order
from src.scorecard import FACTOR, OFFSET  # score = OFFSET + FACTOR·ln(good:bad odds)

N_BANDS = 100
HORIZON = 52  # months 0..51: last payment month (≤ 46) + recovery delay
TEMPLATE = ROOT / "src" / "dashboard_template.html"
VAR_LABELS = {
    "fico_range_low": "FICO score", "annual_inc": "Annual income, $", "dti": "Debt-to-income, %",
    "mort_acc": "Mortgage accounts", "home_ownership": "Home ownership",
    "inq_last_6mths": "Credit inquiries, last 6 months", "revol_util": "Revolving utilisation, %",
    "purpose": "Loan purpose", "credit_hist_months": "Credit history, months",
}


def output_path():
    p = ROOT / "docs" / "index.html"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _r(x, nd=0):
    """Round for JSON: integers for dollars, a few decimals for rates."""
    a = np.round(np.asarray(x, dtype=float), nd)
    return a.astype(int).tolist() if nd == 0 else a.tolist()


def band_cashflows(oot: pd.DataFrame, model: str, mob: pd.Series) -> dict:
    order = score_order(oot, model)
    d = oot.iloc[order].reset_index(drop=True)
    n = len(d)
    edges = np.round(np.linspace(0, n, N_BANDS + 1)).astype(int)
    band = np.searchsorted(edges, np.arange(n), side="right") - 1

    M = d.installment.to_numpy(float)
    A = d.funded_amnt.to_numpy(float)
    pd_ = d[f"pd_{model}"].to_numpy(float)
    m = d[f"decile_{model}"].map(mob).round().to_numpy().astype(int)
    bm = remaining_balance(A, d.int_rate.to_numpy(float) / 1200, M, m)
    L = d.months_paid.to_numpy().astype(int)
    pay = (d.total_pymnt - d.recoveries).to_numpy(float) / L
    rec = (d.recoveries - d.collection_recovery_fee).clip(lower=0).to_numpy(float)

    t = np.arange(HORIZON)
    BP = np.zeros((N_BANDS, HORIZON))
    RB = np.zeros((N_BANDS, HORIZON))
    RP = np.zeros((N_BANDS, HORIZON))
    for b in range(N_BANDS):
        s = band == b
        BP[b] = ((t[None, :] >= 1) & (t[None, :] <= m[s, None])).T @ (pd_[s] * M[s])
        np.add.at(RB[b], m[s] + DELAY, pd_[s] * bm[s])
        RP[b] = ((t[None, :] >= 1) & (t[None, :] <= L[s, None])).T @ pay[s]
        np.add.at(RP[b], L[s] + DELAY, rec[s])
    g = pd.DataFrame({"band": band, "n": 1, "funded": A, "bad": d.bad.astype(int), "pd": pd_, "M": M,
                      "PDM": pd_ * M, "rate_amt": d.int_rate.to_numpy(float) * A,
                      "score": d[f"score_{model}"].to_numpy(float)})
    agg = g.groupby("band").agg(n=("n", "sum"), funded=("funded", "sum"), bad=("bad", "sum"), pd=("pd", "sum"),
                                M=("M", "sum"), PDM=("PDM", "sum"), rate_amt=("rate_amt", "sum"),
                                score_min=("score", "min"))
    return {"n": _r(agg.n), "funded": _r(agg.funded), "bad": _r(agg.bad), "pd": _r(agg.pd, 2),
            "M": _r(agg.M), "PDM": _r(agg.PDM), "rate_amt": _r(agg.rate_amt), "score_min": _r(agg.score_min, 2),
            "BP": [_r(x) for x in BP], "RB": [_r(x) for x in RB], "RP": [_r(x) for x in RP]}


def band_npv(b: dict, rate: float, k: float, lgd: float, c: float, realised: bool) -> np.ndarray:
    """Python twin of the page's NPV function, used to check the bands against Stage 7."""
    v = (1 + rate / 12) ** -np.arange(HORIZON)
    n, funded = np.array(b["n"]), np.array(b["funded"])
    if realised:
        pv = np.array(b["RP"]) @ v
    else:
        good = (np.array(b["M"]) - k * np.array(b["PDM"])) * v[1:TERM + 1].sum()
        pv = good + k * (np.array(b["BP"]) @ v) + k * (1 - lgd) * (np.array(b["RB"]) @ v)
    return pv - funded - n * c


INT_VARS = {"mort_acc", "inq_last_6mths", "credit_hist_months"}  # counts: show whole numbers
STEP5_VARS = {"fico_range_low"}                                   # FICO comes in steps of 5


def _bin_label(s: str, var: str = "") -> str:
    """optbinning interval or category list -> a short, language-neutral label (670, 720–725, 7+, < $22,521)."""
    s = str(s)
    if s.startswith("["):  # categorical: ['RENT' 'NONE'] -> RENT, NONE
        cats = re.findall(r"'([^']*)'", s)
        if cats:
            return ", ".join(x.replace("_", " ") for x in cats)
    m = re.match(r"[\[(]\s*(-?inf|[-\d.]+),\s*(inf|[-\d.]+)\)", s)
    if not m:
        return s
    lo = None if m.group(1) == "-inf" else float(m.group(1))
    hi = None if m.group(2) == "inf" else float(m.group(2))
    if var in INT_VARS or var in STEP5_VARS:
        step = 5 if var in STEP5_VARS else 1
        a = None if lo is None else int(np.ceil(lo / step) * step)          # smallest value in the bin
        b = None if hi is None else int(np.ceil(hi / step) * step) - step   # largest value in the bin
        if a is None:
            return str(b) if b == 0 else f"≤ {b}"
        if b is None:
            return f"{a}+"
        return str(a) if a == b else f"{a}–{b}"
    f = (lambda x: f"${x:,.0f}") if var == "annual_inc" else (lambda x: f"{x:,.1f}")
    if lo is None:
        return f"< {f(hi)}"
    if hi is None:
        return f"≥ {f(lo)}"
    return f"{f(lo)}–{f(hi)}"


def scorecard_spec() -> dict:
    t = pd.read_csv(tables_dir() / "04_scorecard_table.csv").rename(columns={"count": "n_bin"})
    t = t[(t.n_bin > 0) & (t.bin_index >= 0)]
    out = []
    for var, g in t.groupby("variable", sort=False):
        out.append({"name": var, "label": VAR_LABELS.get(var, var),
                    "bins": [{"label": _bin_label(r.bin, var), "points": round(float(r.points), 2),
                              "bad_rate": round(float(r.event_rate), 4), "count": int(r.n_bin)}
                             for r in g.itertuples()]})
    return {"variables": out, "factor": FACTOR, "offset": OFFSET}


def run_dashboard() -> None:
    src = path("processed_dir") / "npv_input.parquet"
    d = pd.read_parquet(src)
    oot = d[d["sample"] == "oot"].reset_index(drop=True)
    assum = pd.read_csv(tables_dir() / "07_npv_assumptions.csv")
    lgd_dev = float(assum.loc[assum.model == "all", "mean_lgd"].iloc[0])
    lgd = max(lgd_dev, CFG["npv"]["lgd_floor"])
    mob = {m: assum[assum.model == m].set_index("score_decile").mean_mob_at_default.astype(float) for m in MODELS}

    bands = {m: band_cashflows(oot, m, mob[m]) for m in MODELS}

    # check: bands reproduce the Stage 7 approval table at base assumptions
    tab = pd.read_csv(tables_dir() / "07_npv_by_approval_rate.csv")
    r0, c = CFG["npv"]["discount_rate_annual"], COST
    worst = 0.0
    for m in MODELS:
        e = np.concatenate([[0], np.cumsum(band_npv(bands[m], r0, 1.0, lgd, c, False))])
        rn = np.concatenate([[0], np.cumsum(band_npv(bands[m], r0, 1.0, lgd, c, True))])
        t = tab[tab.model == m].set_index("approval_rate")
        for a, row in t.iterrows():
            k = int(round(a * N_BANDS))
            worst = max(worst, abs(e[k] - row.total_enpv), abs(rn[k] - row.total_realised_npv_approx))
    print(f"[dashboard] max |band NPV − Stage 7 table| at 8%: ${worst:,.0f}")
    if worst > 50_000:
        raise ValueError("dashboard bands do not reproduce the Stage 7 NPV table")

    # score distribution of 2015 applicants (percentiles) for the scorecard calculator
    sc_q = np.percentile(oot.score_scorecard, np.arange(0, 101))

    vint = pd.read_csv(tables_dir() / "02_vintage_curves.csv")
    perf = pd.read_csv(tables_dir() / "05_performance.csv")
    perf = perf[perf["sample"] == "oot"].iloc[:2]
    roll = pd.read_csv(tables_dir() / "03_roll_rate_matrix_merged_30_60.csv").set_index("from")
    roll4 = pd.read_csv(tables_dir() / "03_roll_rate_matrix.csv").set_index("from")
    el = pd.read_csv(tables_dir() / "03_expected_loss_6m.csv")
    el = el[el.variant.str.startswith("robustness") & (el.start_bucket != "TOTAL")]
    data = {
        "meta": {"n_oot": int(len(oot)), "n_bands": N_BANDS, "horizon": HORIZON, "term": TERM,
                 "base": {"rate": r0, "lgd": round(lgd, 4), "cost": c, "k": 1.0},
                 "bad_rate_oot": round(float(oot.bad.mean()), 4),
                 "gini": {r.model: [round(r.gini, 3), round(r.gini_ci_low, 3), round(r.gini_ci_high, 3)]
                          for r in perf.itertuples()}},
        "bands": bands,
        "scorecard": {**scorecard_spec(), "oot_percentiles": _r(sc_q, 2)},
        "vintages": {q: _r(g.sort_values("mob").cum_default_rate, 5) for q, g in vint.groupby("issue_quarter")},
        "roll": {"states": list(roll.columns), "P": roll.round(4).values.tolist(),
                 "states4": list(roll4.columns), "P4": roll4.round(4).values.tolist(),
                 "exposure": _r(el.exposure_ntd), "lgd": CFG["npv"]["lgd_floor"]},
        "stability": pd.read_csv(tables_dir() / "06_psi_and_level_by_quarter.csv").round(5).to_dict("records"),
        "calibration": pd.read_csv(tables_dir() / "05_calibration_by_decile.csv").round(5).to_dict("records"),
        "price": pd.read_csv(tables_dir() / "08_bad_rate_by_decile_and_rate.csv")
                   .query("sample == 'dev'")[["model", "decile", "rate_tercile", "n", "bad_rate", "mean_int_rate"]]
                   .round(5).to_dict("records"),
        "price_coef": pd.read_csv(tables_dir() / "08_price_coefficient.csv")
                        [["model", "sample", "spec", "odds_ratio_per_pp", "or_ci_low", "or_ci_high"]]
                        .round(4).to_dict("records"),
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", payload)
    out = output_path()
    out.write_text(html)
    print(f"[dashboard] wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1024:,.0f} KB)")
