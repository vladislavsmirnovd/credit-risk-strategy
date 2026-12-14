"""Stage 3: roll-rate (Markov transition) matrix, 6-month forecast, backtest and expected loss
on the UCI Default of Credit Card Clients panel (Taiwan, April-September 2005)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import CFG, connect, figures_dir, path, run_sql, tables_dir
from src.plotting import SERIES, TEXT, TEXT_2, caption, plt

BUCKETS: list[str] = list(CFG["roll_rates"]["buckets"])  # Current, 30, 60, 90+
MERGED: dict[str, list[str]] = {"Current": ["Current"], "30-60": ["30", "60"], "90+": ["90+"]}
HORIZON = 6


# ---------- pure functions (unit-testable) ----------

def counts_matrix(trans: pd.DataFrame, buckets: list[str]) -> np.ndarray:
    """Long (from_bucket, to_bucket, n) -> square count matrix in bucket order."""
    m = trans.pivot_table(index="from_bucket", columns="to_bucket", values="n", aggfunc="sum")
    return m.reindex(index=buckets, columns=buckets).fillna(0).to_numpy(dtype=float)


def normalise(counts: np.ndarray) -> np.ndarray:
    """Row-normalise counts into transition probabilities. An empty row is an error, not a guess."""
    rows = counts.sum(axis=1, keepdims=True)
    if (rows == 0).any():
        raise ValueError(f"Empty row(s) in transition counts: {np.where(rows.ravel() == 0)[0]}")
    return counts / rows


def make_absorbing(P: np.ndarray, state: int) -> np.ndarray:
    """Once in `state`, stay there (90+ treated as default / write-off)."""
    Q = P.copy()
    Q[state, :] = 0.0
    Q[state, state] = 1.0
    return Q


def forecast(d: np.ndarray, P: np.ndarray, k: int) -> np.ndarray:
    """Distribution after k steps: d · P^k."""
    return d @ np.linalg.matrix_power(P, k)


def merge_states(counts: np.ndarray, buckets: list[str], groups: dict[str, list[str]]) -> np.ndarray:
    """Sum rows and columns of a count matrix into merged states (exact equivalent of recoding)."""
    idx = [[buckets.index(b) for b in members] for members in groups.values()]
    out = np.zeros((len(idx), len(idx)))
    for i, ri in enumerate(idx):
        for j, cj in enumerate(idx):
            out[i, j] = counts[np.ix_(ri, cj)].sum()
    return out


def merge_vector(v: np.ndarray, buckets: list[str], groups: dict[str, list[str]]) -> np.ndarray:
    return np.array([sum(v[buckets.index(b)] for b in members) for members in groups.values()])


# ---------- stage ----------

def run_roll_rates() -> None:
    con = connect()
    uci = path("uci_raw_file")
    if not uci.exists():
        raise FileNotFoundError(f"{uci} missing: run `make data` first.")
    run_sql(con, "03_roll_status.sql", uci=str(uci))

    codes = run_sql(con, "03e_status_codes.sql").df()
    codes.to_csv(tables_dir() / "03_pay_codes_by_month.csv", index=False)
    print("\n[roll] Raw PAY codes by month (data check)")
    print(codes.to_string(index=False))
    ones = codes.set_index("pay").loc[1] if 1 in set(codes.pay) else None
    if ones is not None and ones[["apr", "may", "jun", "jul", "aug"]].max() < 0.1 * ones["sep"]:
        print("[roll] WARNING: code 1 (one month late) is almost absent Apr-Aug "
              f"({ones[['apr', 'may', 'jun', 'jul', 'aug']].tolist()}) but {ones['sep']} in Sep. "
              "Coding differs between months; the '30' bucket is unreliable. See NOTES.md, Stage 3.")

    by_pair = run_sql(con, "03g_roll_by_pair.sql").df()
    by_pair.to_csv(tables_dir() / "03_roll_rates_by_month_pair.csv", index=False)
    print("\n[roll] Key roll rates per month pair (data check)")
    print(by_pair.round(4).to_string(index=False))

    dist = run_sql(con, "03c_bucket_distribution.sql").df()
    dist_w = dist.pivot(index="month", columns="bucket", values="share").reindex(
        index=["Apr", "May", "Jun", "Jul", "Aug", "Sep"], columns=BUCKETS).fillna(0)
    dist_w.to_csv(tables_dir() / "03_bucket_distribution_by_month.csv")
    print("\n[roll] Bucket distribution by month")
    print((dist_w * 100).round(2).to_string())

    # ---- full matrix: all five consecutive pairs Apr->Sep
    trans_all = run_sql(con, "03b_transitions.sql", from_start=1, from_end=5).df()
    C = counts_matrix(trans_all, BUCKETS)
    P = normalise(C)
    i90 = BUCKETS.index("90+")
    P_abs = make_absorbing(P, i90)
    _save_matrix(C, BUCKETS, "03_transition_counts.csv", fmt=None)
    _save_matrix(P, BUCKETS, "03_roll_rate_matrix.csv")
    _save_matrix(P_abs, BUCKETS, "03_roll_rate_matrix_absorbing.csv")
    print("\n[roll] Transition counts (rows = from, cols = to)")
    print(pd.DataFrame(C, index=BUCKETS, columns=BUCKETS).astype(int).to_string())
    print("\n[roll] Roll-rate matrix P, %")
    print(pd.DataFrame(P * 100, index=BUCKETS, columns=BUCKETS).round(2).to_string())

    # ---- forecast from September, 1..6 months
    d_sep = dist_w.loc["Sep"].to_numpy()
    fc = pd.DataFrame([forecast(d_sep, P_abs, k) for k in range(0, HORIZON + 1)],
                      index=pd.Index(range(0, HORIZON + 1), name="months_ahead"), columns=BUCKETS)
    fc.to_csv(tables_dir() / "03_forecast_from_september.csv")
    print("\n[roll] Forecast from September (90+ absorbing), % of cards")
    print((fc * 100).round(2).to_string())

    # ---- backtest: P on Apr->May, May->Jun, Jun->Jul; forecast Sep from Jul (2 steps)
    trans_bt = run_sql(con, "03b_transitions.sql", from_start=1, from_end=3).df()
    C_bt = counts_matrix(trans_bt, BUCKETS)
    P_bt = make_absorbing(normalise(C_bt), i90)
    _save_matrix(C_bt, BUCKETS, "03_backtest_transition_counts.csv", fmt=None)
    d_jul = dist_w.loc["Jul"].to_numpy()
    ever90_jul_sep = _ever90(con, 4, 6)
    bt = _backtest_table(d_jul, P_bt, d_sep, BUCKETS, ever90=(ever90_jul_sep, "90+ ever Jul–Sep"))
    bt.to_csv(tables_dir() / "03_backtest_september.csv", index=False)
    print(f"\n[roll] Backtest (P from Apr->Jul, rows observed: "
          f"{dict(zip(BUCKETS, C_bt.sum(axis=1).astype(int)))}), forecast Sep from Jul")
    print(bt.to_string(index=False))

    # ---- robustness variant: merge 30 and 60 (neutralises the code-1 inconsistency)
    mb = list(MERGED)
    C_m, C_bt_m = merge_states(C, BUCKETS, MERGED), merge_states(C_bt, BUCKETS, MERGED)
    P_m_abs = make_absorbing(normalise(C_m), mb.index("90+"))
    P_bt_m = make_absorbing(normalise(C_bt_m), mb.index("90+"))
    d_sep_m, d_jul_m = merge_vector(d_sep, BUCKETS, MERGED), merge_vector(d_jul, BUCKETS, MERGED)
    _save_matrix(normalise(C_m), mb, "03_roll_rate_matrix_merged_30_60.csv")
    bt_m = _backtest_table(d_jul_m, P_bt_m, d_sep_m, mb, ever90=(ever90_jul_sep, "90+ ever Jul–Sep"))
    bt_m.to_csv(tables_dir() / "03_backtest_september_merged_30_60.csv", index=False)
    print("\n[roll] Robustness: 30 and 60 merged, roll-rate matrix %")
    print(pd.DataFrame(normalise(C_m) * 100, index=mb, columns=mb).round(2).to_string())
    print("\n[roll] Robustness backtest (30-60 merged), Sep from Jul")
    print(bt_m.to_string(index=False))

    # ---- consistent-window backtest: months Apr-Aug share one coding. P on Apr->May, May->Jun;
    #      forecast Aug from Jun (2 steps). 30 and 60 merged because code 1 does not occur there.
    trans_cw = run_sql(con, "03b_transitions.sql", from_start=1, from_end=2).df()
    P_cw = make_absorbing(normalise(merge_states(counts_matrix(trans_cw, BUCKETS), BUCKETS, MERGED)),
                          mb.index("90+"))
    d_jun_m = merge_vector(dist_w.loc["Jun"].to_numpy(), BUCKETS, MERGED)
    d_aug_m = merge_vector(dist_w.loc["Aug"].to_numpy(), BUCKETS, MERGED)
    bt_cw = _backtest_table(d_jun_m, P_cw, d_aug_m, mb, ever90=(_ever90(con, 3, 5), "90+ ever Jun–Aug"))
    bt_cw.to_csv(tables_dir() / "03_backtest_august_consistent_window.csv", index=False)
    print("\n[roll] Consistent-window backtest (P on Apr->Jun, forecast Aug from Jun, 30-60 merged)")
    print(bt_cw.to_string(index=False))

    # ---- expected loss in 6 months on September balances
    bal = run_sql(con, "03d_balances_by_bucket.sql").df().set_index("bucket").reindex(BUCKETS).fillna(0)
    lgd = CFG["npv"]["lgd_floor"]
    el = _expected_loss(bal, P_abs, BUCKETS, i90, lgd, "4 buckets (30 and 60 separate)")
    bal_m = pd.DataFrame({"exposure": merge_vector(bal.exposure.to_numpy(), BUCKETS, MERGED),
                          "n_cards": merge_vector(bal.n_cards.to_numpy(), BUCKETS, MERGED)}, index=mb)
    el_m = _expected_loss(bal_m, P_m_abs, mb, mb.index("90+"), lgd, "robustness (30-60 merged)")
    el_all = pd.concat([el, el_m], ignore_index=True)
    el_all.to_csv(tables_dir() / "03_expected_loss_6m.csv", index=False)
    print(f"\n[roll] Negative September bills floored at 0: {int(bal.n_negative_bill.sum())} cards")
    print("\n[roll] 6-month expected loss on September balances (LGD = lgd_floor = "
          f"{lgd})")
    print(el_all.to_string(index=False))

    _plot_heatmap(P, C, BUCKETS)
    _plot_backtest([(bt, "Sep from Jul, 4 buckets"),
                    (bt_m, "Sep from Jul, 30–60 merged"),
                    (bt_cw, "Consistent window: Aug from Jun")])


def _ever90(con, m_start: int, m_end: int) -> float:
    return float(run_sql(con, "03f_ever_90.sql", m_start=m_start, m_end=m_end).fetchone()[0])


def _backtest_table(d_from, P_abs, d_actual, buckets, steps: int = 2, ever90=None) -> pd.DataFrame:
    """Forecast `steps` months ahead and compare with actual. Columns: start, forecast, actual,
    error, and the error of a naive 'nothing changes' benchmark. With 90+ absorbing, the forecast
    90+ share is 'ever reached 90+'; the optional ever90=(value, label) row compares it like-for-like."""
    fc = forecast(d_from, P_abs, steps)
    out = pd.DataFrame({
        "bucket": buckets,
        "start_actual_pct": d_from * 100,
        "forecast_pct": fc * 100,
        "actual_pct": d_actual * 100,
        "error_pp": (fc - d_actual) * 100,
        "naive_error_pp": (d_from - d_actual) * 100,   # benchmark: end = start
    })
    if ever90 is not None:
        value, label = ever90
        i90 = buckets.index("90+")
        out.loc[len(out)] = [label, d_from[i90] * 100, fc[i90] * 100, value * 100,
                             (fc[i90] - value) * 100, (d_from[i90] - value) * 100]
    return out.round(3)


def _expected_loss(bal, P_abs, buckets, i90, lgd, variant) -> pd.DataFrame:
    p90 = np.linalg.matrix_power(P_abs, HORIZON)[:, i90]   # P(in 90+ after 6 months | start bucket)
    rows = pd.DataFrame({
        "variant": variant,
        "start_bucket": buckets,
        "n_cards": bal["n_cards"].to_numpy(),
        "exposure_ntd": bal["exposure"].to_numpy(),
        "p_reach_90_in_6m": p90,
    })
    rows["exposure_to_90"] = rows.exposure_ntd * rows.p_reach_90_in_6m
    total = pd.DataFrame([{
        "variant": variant, "start_bucket": "TOTAL",
        "n_cards": rows.n_cards.sum(), "exposure_ntd": rows.exposure_ntd.sum(),
        "p_reach_90_in_6m": rows.exposure_to_90.sum() / rows.exposure_ntd.sum(),
        "exposure_to_90": rows.exposure_to_90.sum(),
    }])
    out = pd.concat([rows, total], ignore_index=True)
    out["expected_loss_ntd"] = out.exposure_to_90 * lgd
    out["expected_loss_pct_of_balances"] = out.expected_loss_ntd / out.loc[out.start_bucket == "TOTAL", "exposure_ntd"].iloc[0]
    return out.round({"p_reach_90_in_6m": 4, "exposure_ntd": 0, "exposure_to_90": 0,
                      "expected_loss_ntd": 0, "expected_loss_pct_of_balances": 4})


def _save_matrix(M, buckets, name, fmt="%.6f") -> None:
    df = pd.DataFrame(M, index=pd.Index(buckets, name="from"), columns=buckets)
    df.to_csv(tables_dir() / name, float_format=fmt)


def _plot_heatmap(P, C, buckets) -> None:
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "seq", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    ax.imshow(P * 100, cmap=cmap, vmin=0, vmax=100)
    ax.grid(False)
    for i in range(len(buckets)):
        for j in range(len(buckets)):
            v = P[i, j] * 100
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9,
                    color="white" if v > 55 else TEXT)
    n_rows = C.sum(axis=1).astype(int)
    ax.set_xticks(range(len(buckets)), buckets)
    ax.set_yticks(range(len(buckets)), [f"{b}\n(n={n:,})" for b, n in zip(buckets, n_rows)])
    ax.set_xlabel("Bucket next month")
    ax.set_ylabel("Bucket this month")
    ax.set_title("Monthly roll-rate matrix, Apr→Sep 2005")
    for s in ax.spines.values():
        s.set_visible(False)
    caption(fig, "UCI Default of Credit Card Clients (Taiwan, 30,000 cards); 5 monthly transitions pooled.\n"
                 "Row '30' rests on only 34 transitions: code 1 is nearly absent Apr–Aug (coding inconsistency).")
    fig.tight_layout()
    fig.savefig(figures_dir() / "03_roll_rate_matrix.png")
    plt.close(fig)


def _plot_backtest(panels: list[tuple[pd.DataFrame, str]]) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 4), sharey=True,
                             gridspec_kw={"width_ratios": [len(p[0]) - 1 for p in panels]})
    w = 0.38
    for ax, (df, title) in zip(axes, panels):
        d = df[df.bucket != "Current"].reset_index(drop=True)
        x = np.arange(len(d))
        ax.bar(x - (w + 0.02) / 2, d.actual_pct, width=w, color=SERIES[0], label="Actual")
        ax.bar(x + (w + 0.02) / 2, d.forecast_pct, width=w, color=SERIES[1], label="Forecast (2 months ahead)")
        for xi, (a, f) in enumerate(zip(d.actual_pct, d.forecast_pct)):
            ax.text(xi - (w + 0.02) / 2, a, f"{a:.1f}", ha="center", va="bottom", fontsize=7, color=TEXT_2)
            ax.text(xi + (w + 0.02) / 2, f, f"{f:.1f}", ha="center", va="bottom", fontsize=7, color=TEXT_2)
        ax.set_xticks(x, [b.replace(" ever ", "\never ") for b in d.bucket], fontsize=7)
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("Share of cards, %")
    axes[0].legend(loc="upper left")
    fig.suptitle("Roll-rate backtests: forecast vs actual delinquency buckets", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=TEXT)
    caption(fig, "90+ absorbing in the forecast, so its 90+ share means 'reached 90+'; '90+ ever' is the like-for-like "
                 "actual. Current = remainder (not shown).\nSeptember code 1 ('30') is a coding break: "
                 "almost absent Apr–Aug, 12% of cards in Sep.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "03_rollrate_backtest.png")
    plt.close(fig)


if __name__ == "__main__":
    run_roll_rates()
