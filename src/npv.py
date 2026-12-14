"""Stage 7: expected NPV per loan and the profit-maximising approval cut-off, for both models.

PV_good = Σ_{t=1..36} M/(1+δ)^t − A − c
PV_bad  = Σ_{t=1..m} M/(1+δ)^t + (1 − LGD)·B_m/(1+δ)^(m+5) − A − c
ENPV    = (1 − PD)·PV_good + PD·PV_bad
m = mean months on book at default in the loan's dev score decile; B_m = principal left after m instalments;
LGD = max(mean dev LGD, lgd_floor). PD is the model's PD, calibrated on 2012–14 only.

Checks against reality on 2015: realised profit (payments − funded − c, undiscounted) and an
approximate realised NPV (actual payments spread evenly up to the last payment month, recoveries 5 months
later, discounted at the same rate). Annual returns (IRR) of each score band show where the cut-off sits
for any cost of funds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.challenger import challenger_scored_path
from src.common import CFG, RANDOM_SEED, connect, figures_dir, loans_parquet, path, render_sql, run_sql, tables_dir
from src.plotting import SERIES, TEXT, TEXT_2, caption, plt
from src.scorecard import scored_path

NP = CFG["npv"]
TERM = CFG["data"]["term_months"]
COST = NP["acquisition_cost_per_loan"]
DELAY = NP["recovery_delay_months"]
MODELS = {"scorecard": "Scorecard", "challenger": "LightGBM"}


# ---------- formulas (unit-tested) ----------

def annuity_factor(n, delta: float):
    """Σ_{t=1..n} (1+δ)^−t. n may be an array; δ = 0 gives n."""
    n = np.asarray(n, dtype=float)
    if delta == 0:
        return n
    return (1 - (1 + delta) ** (-n)) / delta


def remaining_balance(amount, monthly_rate, instalment, m):
    """Principal left after m level instalments: A(1+r)^m − M((1+r)^m − 1)/r, floored at 0."""
    a, r, M, m = (np.asarray(x, dtype=float) for x in (amount, monthly_rate, instalment, m))
    g = (1 + r) ** m
    b = np.where(r > 0, a * g - M * (g - 1) / np.where(r > 0, r, 1), a - M * m)
    return np.maximum(b, 0.0)


def pv_good(amount, instalment, delta: float, cost: float, term: int = TERM):
    return np.asarray(instalment, dtype=float) * annuity_factor(term, delta) - np.asarray(amount, dtype=float) - cost


def pv_bad(amount, instalment, monthly_rate, m, lgd: float, delta: float, cost: float, delay: int):
    m = np.asarray(m, dtype=float)
    b_m = remaining_balance(amount, monthly_rate, instalment, m)
    return (np.asarray(instalment, dtype=float) * annuity_factor(m, delta)
            + (1 - lgd) * b_m / (1 + delta) ** (m + delay) - np.asarray(amount, dtype=float) - cost)


def enpv(pd_, pv_g, pv_b):
    pd_ = np.asarray(pd_, dtype=float)
    return (1 - pd_) * pv_g + pd_ * pv_b


def solve_rate(f, lo: float = -0.9, hi: float = 2.0, tol: float = 1e-7) -> float:
    """Annual nominal rate r with f(r) = 0 for a decreasing f (NPV in the discount rate), by bisection."""
    if f(lo) < 0:
        return np.nan
    if f(hi) > 0:
        return np.nan
    for _ in range(100):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


# ---------- per-loan values ----------

def base_assumptions(lgd_dev: float) -> dict:
    return {"discount_rate_annual": NP["discount_rate_annual"], "acquisition_cost": COST,
            "lgd": max(lgd_dev, NP["lgd_floor"]), "pd_multiplier": 1.0}


def loan_enpv(d: pd.DataFrame, model: str, mob: pd.Series, a: dict) -> np.ndarray:
    delta = a["discount_rate_annual"] / 12
    m = d[f"decile_{model}"].map(mob).round().to_numpy()
    pvg = pv_good(d.funded_amnt, d.installment, delta, a["acquisition_cost"])
    pvb = pv_bad(d.funded_amnt, d.installment, d.int_rate / 1200, m, min(a["lgd"], 1.0), delta,
                 a["acquisition_cost"], DELAY)
    p = np.clip(d[f"pd_{model}"].to_numpy() * a["pd_multiplier"], 0, 1)
    return enpv(p, pvg, pvb)


def realised_npv(d: pd.DataFrame, annual_rate: float, cost: float = COST) -> np.ndarray:
    """Approximate realised NPV: non-recovery payments spread evenly over months 1..L (L = last payment month),
    net recoveries L + delay months later. Prepayment lumps are spread too, which slightly flatters PV."""
    delta = annual_rate / 12
    L = d.months_paid.to_numpy(dtype=float)
    pay = (d.total_pymnt - d.recoveries).to_numpy() / L
    rec = (d.recoveries - d.collection_recovery_fee).clip(lower=0).to_numpy()
    return pay * annuity_factor(L, delta) + rec / (1 + delta) ** (L + DELAY) - d.funded_amnt.to_numpy() - cost


def score_order(d: pd.DataFrame, model: str) -> np.ndarray:
    """Best score first; ties broken by loan id so the order is reproducible."""
    return np.lexsort((d.id.to_numpy(), -d[f"score_{model}"].to_numpy()))


def approval_table(d: pd.DataFrame, model: str, e: np.ndarray, rnpv: np.ndarray | None = None,
                   step: float = NP["approval_step"]) -> pd.DataFrame:
    """Approve the best-scored share of OOT loans at each approval rate (0% = approve nobody)."""
    order = score_order(d, model)
    cum = lambda x: np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=float)[order])])
    c_bad, c_e, c_pd, c_fund = cum(d.bad), cum(e), cum(d[f"pd_{model}"]), cum(d.funded_amnt)
    c_real = cum(d.realised_profit - COST)
    c_rnpv = cum(rnpv) if rnpv is not None else None
    score_sorted = d[f"score_{model}"].to_numpy()[order]
    rows = []
    for rate in np.round(np.arange(0, 1 + 1e-9, step), 4):
        k = int(round(rate * len(d)))
        row = {"model": model, "approval_rate": rate, "n_approved": k,
               "score_cutoff": score_sorted[k - 1] if k else np.nan,
               "mean_pd": c_pd[k] / k if k else np.nan, "actual_bad_rate": c_bad[k] / k if k else np.nan,
               "funded": c_fund[k], "total_enpv": c_e[k], "total_realised_profit": c_real[k]}
        if c_rnpv is not None:
            row["total_realised_npv_approx"] = c_rnpv[k]
        rows.append(row)
    return pd.DataFrame(rows)


def best_row(tab: pd.DataFrame, col: str = "total_enpv") -> pd.Series:
    """Maximum of col; ties (e.g. all non-positive) resolved to the lowest approval rate."""
    return tab.loc[tab[col].idxmax()]


# ---------- stage ----------

def run_npv() -> None:
    con = connect()
    src = path("processed_dir") / "npv_input.parquet"
    sql = render_sql("07_npv_input.sql", loans=loans_parquet(), scored=scored_path(), challenger=challenger_scored_path())
    con.execute(f"COPY ({sql}) TO '{src}' (FORMAT parquet)")
    assum = run_sql(con, "07b_npv_assumptions.sql", npv_input=src).df()
    lgd_dev = float(assum.loc[assum.model == "all", "mean_lgd"].iloc[0])
    base = base_assumptions(lgd_dev)
    mob = {m: assum[assum.model == m].set_index("score_decile").mean_mob_at_default.astype(float) for m in MODELS}

    d = pd.read_parquet(src)
    oot = d[d["sample"] == "oot"].reset_index(drop=True)
    r0 = base["discount_rate_annual"]
    print(f"[npv] OOT loans {len(oot):,}; funded ${oot.funded_amnt.sum() / 1e9:.2f}bn; actual bad rate {oot.bad.mean():.2%}; "
          f"mean int_rate {oot.int_rate.mean():.2f}%")
    print(f"[npv] assumptions: discount {r0:.0%} a year (δ = r/12), c = ${COST}, "
          f"LGD = max(dev mean {lgd_dev:.3f}, floor {NP['lgd_floor']}) = {base['lgd']:.3f}, recovery delay {DELAY} months")
    print("[npv] mean MOB at default by dev score decile (1 = riskiest):")
    print(pd.DataFrame(mob).round(1).T.to_string())

    # 1. per-loan ENPV, realised NPV and the approval tables
    rnpv = realised_npv(oot, r0)
    enpvs = {m: loan_enpv(oot, m, mob[m], base) for m in MODELS}
    tab = pd.concat([approval_table(oot, m, enpvs[m], rnpv) for m in MODELS], ignore_index=True)
    oot[["id", "bad", "funded_amnt", "int_rate", "realised_profit"]].assign(
        realised_npv_approx=rnpv, **{f"enpv_{m}": enpvs[m] for m in MODELS}
    ).to_parquet(path("processed_dir") / "npv_oot.parquet", index=False)

    # 2. recommended cut-off (max total ENPV, approving nobody allowed) and realised checks
    rec = []
    for m in MODELS:
        t = tab[tab.model == m].reset_index(drop=True)
        b = best_row(t)
        nz = best_row(t[t.approval_rate > 0])
        rp, rn = best_row(t, "total_realised_profit"), best_row(t, "total_realised_npv_approx")
        rec.append({"model": m, "recommended_approval_rate": b.approval_rate, "total_enpv_at_recommended": b.total_enpv,
                    "best_nonzero_approval_rate": nz.approval_rate, "best_nonzero_total_enpv": nz.total_enpv,
                    "best_nonzero_bad_rate": nz.actual_bad_rate, "best_nonzero_score_cutoff": nz.score_cutoff,
                    "enpv_approve_all": t.total_enpv.iloc[-1],
                    "realised_profit_best_approval_rate": rp.approval_rate, "realised_profit_at_best": rp.total_realised_profit,
                    "realised_npv_best_approval_rate": rn.approval_rate, "realised_npv_at_best": rn.total_realised_npv_approx,
                    "realised_profit_approve_all": t.total_realised_profit.iloc[-1],
                    "realised_npv_approve_all": t.total_realised_npv_approx.iloc[-1],
                    "expected_return_all": solve_rate(
                        lambda r: loan_enpv(oot, m, mob[m], {**base, "discount_rate_annual": r}).sum()),
                    "realised_return_all_approx": solve_rate(lambda r: realised_npv(oot, r).sum())})
    rec = pd.DataFrame(rec)

    # 3. annual return (IRR) of each 5% score band: expected (from ENPV) and realised (approx.)
    step = NP["approval_step"]
    bands = []
    for m in MODELS:
        order = score_order(oot, m)
        n = len(oot)
        for j, lo in enumerate(np.round(np.arange(0, 1, step), 4)):
            idx = order[int(round(lo * n)): int(round((lo + step) * n))]
            b = oot.iloc[idx]
            f_exp = lambda r, b=b: loan_enpv(b, m, mob[m], {**base, "discount_rate_annual": r}).sum()
            f_real = lambda r, b=b: realised_npv(b, r).sum()
            bands.append({"model": m, "band": j + 1, "approval_from": lo, "approval_to": lo + step,
                          "mean_pd": b[f"pd_{m}"].mean(), "actual_bad_rate": b.bad.mean(),
                          "mean_int_rate": b.int_rate.mean(), "band_enpv": enpvs[m][idx].sum(),
                          "band_realised_npv_approx": rnpv[idx].sum(),
                          "expected_return": solve_rate(f_exp), "realised_return_approx": solve_rate(f_real)})
    bands = pd.DataFrame(bands)

    # 4. best cut-off as a function of the cost of funds
    by_rate, curves = [], []
    for r in np.round(np.arange(0.03, 0.1001, 0.005), 4):
        a = {**base, "discount_rate_annual": r}
        rn = realised_npv(oot, r)
        for m in MODELS:
            t = approval_table(oot, m, loan_enpv(oot, m, mob[m], a), rn)
            if any(np.isclose(r, x) for x in NP["curve_rates"]):
                curves.append(t.assign(discount_rate_annual=r))
            b, br = best_row(t), best_row(t, "total_realised_npv_approx")
            by_rate.append({"discount_rate_annual": r, "model": m, "best_approval_rate": b.approval_rate,
                            "best_total_enpv": b.total_enpv, "actual_bad_rate_at_best": b.actual_bad_rate,
                            "realised_npv_at_best": b.total_realised_npv_approx,
                            "realised_npv_best_approval_rate": br.approval_rate,
                            "realised_npv_at_realised_best": br.total_realised_npv_approx,
                            "enpv_at_realised_best": br.total_enpv,
                            "actual_bad_rate_at_realised_best": br.actual_bad_rate})
    by_rate = pd.DataFrame(by_rate)

    # 5. sensitivity: each assumption ±20%
    sens = []
    for m in MODELS:
        b0 = best_row(tab[tab.model == m])
        for param, label in [("discount_rate_annual", "Discount rate"), ("lgd", "LGD"),
                             ("acquisition_cost", "Acquisition cost"), ("pd_multiplier", "PD level (extra)")]:
            for sign in (-1, 1):
                a = dict(base)
                a[param] = base[param] * (1 + sign * NP["sensitivity_shift"])
                t = approval_table(oot, m, loan_enpv(oot, m, mob[m], a))
                b = best_row(t)
                sens.append({"model": m, "assumption": label, "shift": f"{sign * NP['sensitivity_shift']:+.0%}",
                             "value": min(a[param], 1.0) if param == "lgd" else a[param],
                             "best_approval_rate": b.approval_rate, "best_total_enpv": b.total_enpv,
                             "change_in_best_enpv": b.total_enpv - b0.total_enpv,
                             "enpv_approve_all": t.total_enpv.iloc[-1]})
    sens = pd.DataFrame(sens)

    # 6. money value of the better ranking: realised outcome, LightGBM − scorecard, same approval rate
    cmp = []
    real_profit = oot.realised_profit.to_numpy() - COST
    for rate in [0.5, 0.7, 0.8, 0.9]:
        k = int(round(rate * len(oot)))
        acc = {}
        for m in MODELS:
            mask = np.zeros(len(oot), dtype=bool)
            mask[score_order(oot, m)[:k]] = True
            acc[m] = mask
        sw = acc["challenger"].astype(float) - acc["scorecard"].astype(float)
        irr = {mm: solve_rate(lambda r, a=acc[mm]: realised_npv(oot[a], r).sum()) for mm in MODELS}
        vol = {mm: oot.funded_amnt[acc[mm]].sum() for mm in MODELS}
        for metric, x in [("realised profit", real_profit), ("realised NPV (approx.)", rnpv)]:
            diff = x * sw
            boot = _bootstrap_sum(diff, CFG["n_bootstrap"])
            cmp.append({"approval_rate": rate, "metric": metric, "challenger_minus_scorecard": diff.sum(),
                        "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975),
                        "bad_rate_scorecard": oot.bad[acc["scorecard"]].mean(),
                        "bad_rate_challenger": oot.bad[acc["challenger"]].mean(),
                        "loans_swapped": int((acc["challenger"] & ~acc["scorecard"]).sum()),
                        "funded_scorecard": vol["scorecard"], "funded_challenger": vol["challenger"],
                        "realised_return_scorecard": irr["scorecard"], "realised_return_challenger": irr["challenger"]})
    cmp = pd.DataFrame(cmp)

    assum.to_csv(tables_dir() / "07_npv_assumptions.csv", index=False)
    tab.to_csv(tables_dir() / "07_npv_by_approval_rate.csv", index=False)
    rec.to_csv(tables_dir() / "07_recommended_cutoff.csv", index=False)
    bands.to_csv(tables_dir() / "07_return_by_score_band.csv", index=False)
    by_rate.to_csv(tables_dir() / "07_best_cutoff_by_discount_rate.csv", index=False)
    sens.to_csv(tables_dir() / "07_sensitivity.csv", index=False)
    cmp.to_csv(tables_dir() / "07_model_profit_comparison.csv", index=False)
    curves = pd.concat(curves, ignore_index=True)
    curves.to_csv(tables_dir() / "07_npv_curve_by_cost_of_funds.csv", index=False)

    mm = lambda x: f"{x / 1e6:,.1f}"
    show = tab.copy()
    for c in ["funded", "total_enpv", "total_realised_profit", "total_realised_npv_approx"]:
        show[c] = show[c].map(mm)
    print("\n[npv] Approval-rate table, OOT 2015 ($M)")
    print(show.round(4).to_string(index=False))
    print("\n[npv] Recommended cut-off and realised checks")
    print(rec.T.to_string())
    print("\n[npv] Annual return by 5% score band (1 = best scores): expected vs realised (approx.)")
    print(bands.round(4).to_string(index=False))
    print("\n[npv] Best approval rate by cost of funds")
    print(by_rate.round(4).to_string(index=False))
    print("\n[npv] Sensitivity (±20%)")
    print(sens.round(4).to_string(index=False))
    print("\n[npv] LightGBM − scorecard at the same approval rate (paired bootstrap 95% CI)")
    print(cmp.round(4).to_string(index=False))

    _plot_cutoff(tab, rec)
    _plot_band_returns(bands)
    _plot_tornado(sens, rec)
    _plot_npv_curves(curves)


def _bootstrap_sum(x: np.ndarray, n_boot: int, seed: int = RANDOM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(x)
    return np.array([x[rng.integers(0, n, n)].sum() for _ in range(n_boot)])


# ---------- plots ----------

def _plot_cutoff(tab: pd.DataFrame, rec: pd.DataFrame) -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    t0 = tab[tab.approval_rate > 0]
    for i, (m, label) in enumerate(MODELS.items()):
        t = t0[t0.model == m]
        x = t.approval_rate * 100
        a1.plot(x, t.total_enpv / 1e6, color=SERIES[i], marker="o", markersize=3.5, label=f"{label}: expected NPV")
        a1.plot(x, t.total_realised_npv_approx / 1e6, color=SERIES[i], linestyle="--", linewidth=1.5,
                label=f"{label}: realised NPV (approx.)")
        a2.plot(x, t.actual_bad_rate * 100, color=SERIES[i], marker="o", markersize=3.5, label=f"{label}: actual")
        a2.plot(x, t.mean_pd * 100, color=SERIES[i], linestyle="--", linewidth=1.5, label=f"{label}: predicted")
    a1.axhline(0, color=TEXT, linewidth=0.8)
    a1.text(98, a1.get_ylim()[1] - (a1.get_ylim()[1] - a1.get_ylim()[0]) * 0.06,
            f"At an {CFG['npv']['discount_rate_annual']:.0%} cost of funds every approval rate has negative NPV;\n"
            f"the value-maximising choice is to approve nobody.", fontsize=8, color=TEXT, ha="right", va="top")
    a1.set_ylabel("OOT 2015 total, $M")
    a1.set_title(f"NPV at an {CFG['npv']['discount_rate_annual']:.0%} discount rate and bad rate, by approval rate, OOT 2015")
    a1.legend(loc="lower left", fontsize=8)
    a2.set_ylabel("Bad rate of approved, %")
    a2.set_xlabel("Approval rate, % of 2015 loans (best scores approved first)")
    a2.legend(loc="upper left", fontsize=8, ncol=2)
    a2.set_ylim(0, tab.actual_bad_rate.max() * 100 * 1.35)
    a2.set_xticks(range(0, 101, 10))
    caption(fig, "Expected NPV uses 2012–14-calibrated PD. Realised NPV: "
                 "actual payments spread to the last payment month, discounted at the same rate.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "07_npv_by_approval_rate.png")
    plt.close(fig)


def _plot_band_returns(bands: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (m, label) in enumerate(MODELS.items()):
        b = bands[bands.model == m]
        x = (b.approval_from + b.approval_to) / 2 * 100
        ax.plot(x, b.expected_return * 100, color=SERIES[i], marker="o", markersize=4, label=f"{label}: expected")
        ax.plot(x, b.realised_return_approx * 100, color=SERIES[i], linestyle="--", marker="o", markersize=3,
                linewidth=1.5, label=f"{label}: realised (approx.)")
    r0 = CFG["npv"]["discount_rate_annual"] * 100
    ax.axhline(r0, color=TEXT, linewidth=1, linestyle=":")
    ax.text(1, r0 + 0.15, f"cost of funds {r0:.0f}%", fontsize=8, color=TEXT)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xlabel("Score band, % of 2015 loans ranked best to worst (5% bands)")
    ax.set_ylabel("Annual return of the band (IRR), %")
    ax.set_title("Expected vs realised annual return by score band, OOT 2015")
    ax.set_xticks(range(0, 101, 10))
    ax.legend(loc="lower left", fontsize=8)
    caption(fig, "A band is worth approving when its return exceeds the cost of funds. Return net of $150 acquisition "
                 "cost; expected uses 2012–14-calibrated PD.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "07_return_by_score_band.png")
    plt.close(fig)


def _plot_tornado(sens: pd.DataFrame, rec: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    sens = sens.copy()
    base_all = rec.set_index("model").enpv_approve_all
    sens["change_all"] = sens.enpv_approve_all - sens.model.map(base_all)
    order = (sens[sens.model == "scorecard"].groupby("assumption").change_all
             .apply(lambda s: s.abs().max()).sort_values().index.tolist())
    span = sens.change_all.abs().max() / 1e6
    for ax, (m, label) in zip(axes, MODELS.items()):
        s = sens[sens.model == m]
        base_rate = rec.loc[rec.model == m, "recommended_approval_rate"].iloc[0]
        for y, a in enumerate(order):
            for shift, color in [("-20%", SERIES[2]), ("+20%", SERIES[3])]:
                r = s[(s.assumption == a) & (s["shift"] == shift)].iloc[0]
                v = r.change_all / 1e6
                ax.barh(y, v, color=color, height=0.6, label=f"Assumption {shift}" if y == 0 else None)
                moved = f"  best cut-off: approve {r.best_approval_rate:.0%}" if r.best_approval_rate != base_rate else ""
                ax.text(v + (span * 0.03 if v >= 0 else -span * 0.03), y,
                        f"{v:+,.0f}{moved}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=7, color=TEXT_2)
        ax.axvline(0, color=TEXT, linewidth=0.8)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order)
        ax.set_xlim(-span * 1.9, span * 1.9)
        ax.set_xlabel("Change in total ENPV of the whole 2015 book, $M")
        base_v = base_all[m] / 1e6
        sign = "−" if base_v < 0 else ""
        ax.set_title(f"{label}: base whole-book ENPV {sign}${abs(base_v):,.0f}M, best: approve {base_rate:.0%}")
        ax.grid(axis="y", visible=False)
    axes[1].legend(loc="lower right", fontsize=8)
    caption(fig, "Each assumption moved ±20% alone. Bars: change in ENPV if all 2015 loans are approved; the label says when "
                 "the best cut-off moves away from 0%. LGD capped at 1. PD level is an extra test.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "07_sensitivity_tornado.png")
    plt.close(fig)


if __name__ == "__main__":
    run_npv()


def _plot_npv_curves(curves: pd.DataFrame, model: str = "challenger") -> None:
    """Realised NPV of approving the best-scored x% of 2015 loans, one line per cost of funds."""
    ramp = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # ordinal blue ramp: cheaper → dearer funds
    fig, ax = plt.subplots(figsize=(9, 5))
    rates = sorted(curves.discount_rate_annual.unique())
    for i, r in enumerate(rates):
        c = curves[(curves.model == model) & (curves.discount_rate_annual == r)].sort_values("approval_rate")
        y = c.total_realised_npv_approx / 1e6
        ax.plot(c.approval_rate * 100, y, color=ramp[i % len(ramp)], marker="o", markersize=3)
        b = c.loc[c.total_realised_npv_approx.idxmax()]
        label = f"{r:.0%} cost of funds"
        if b.total_realised_npv_approx > 0:
            ax.plot(b.approval_rate * 100, b.total_realised_npv_approx / 1e6, "o", color=ramp[i % len(ramp)],
                    markersize=9, markeredgecolor="white", markeredgewidth=1.5, zorder=5)
            ax.annotate(f"best: approve {b.approval_rate:.0%}, +${b.total_realised_npv_approx / 1e6:.0f}M",
                        (b.approval_rate * 100, b.total_realised_npv_approx / 1e6), xytext=(6, 8),
                        textcoords="offset points", fontsize=8, color=TEXT)
        ax.text(101.5, y.iloc[-1], label + ("" if b.total_realised_npv_approx > 0 else ": nobody"),
                fontsize=8, color=TEXT, va="center")
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.08)  # room for the "best" labels under the title
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 10))
    ax.set_xlabel("Approval rate, % of 2015 loans (best LightGBM scores approved first)")
    ax.set_ylabel("Realised NPV of approved loans, $M")
    ax.set_title("NPV of the 2015 book by approval rate, at four costs of funds")
    caption(fig, "Actual 2015 payments, discounted at each cost of funds (approximate timing: payments spread "
                 "to the last payment month), net of $150 acquisition cost per loan.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "07_npv_curve_by_cost_of_funds.png")
    plt.close(fig)
