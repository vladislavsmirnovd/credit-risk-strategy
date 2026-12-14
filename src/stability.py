"""Stage 6: population stability (PSI) of both model scores and of every candidate feature,
development (2012–14) → out-of-time (2015), plus a quarterly monitoring view and the scorecard's
characteristic analysis (how many points each variable's drift moves the average score)."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from src import features as F
from src.challenger import challenger_scored_path
from src.common import CFG, connect, figures_dir, path, run_sql, sql_list, tables_dir
from src.plotting import SERIES, TEXT, TEXT_2, caption, plt
from src.scorecard import load_model_input, model_path, scored_path

ST = CFG["stability"]
MODELS = {"scorecard": "Scorecard", "challenger": "LightGBM challenger"}


# ---------- PSI ----------

def psi(expected, actual, floor: float = ST["share_floor"]) -> float:
    """PSI = Σ (a − e) · ln(a / e) over bins, with e, a the expected and actual shares.
    Counts or shares may be passed; empty bins are floored so the log is defined."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e, a = e / e.sum(), a / a.sum()
    e, a = np.maximum(e, floor), np.maximum(a, floor)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_contributions(expected: pd.Series, actual: pd.Series, floor: float = ST["share_floor"]) -> pd.DataFrame:
    """Per-bin shares and PSI terms; expected/actual are counts indexed by bin (union of bins used)."""
    idx = expected.index.union(actual.index)
    e = expected.reindex(idx, fill_value=0).astype(float)
    a = actual.reindex(idx, fill_value=0).astype(float)
    es, as_ = np.maximum(e / e.sum(), floor), np.maximum(a / a.sum(), floor)
    return pd.DataFrame({"expected_share": e / e.sum(), "actual_share": a / a.sum(),
                         "psi_term": (as_ - es) * np.log(as_ / es)}, index=idx)


def status(value: float) -> str:
    if value < ST["stable_below"]:
        return "stable"
    return "monitor" if value < ST["monitor_below"] else "significant shift"


# ---------- data ----------

def stability_input_path():
    return path("processed_dir") / "stability_input.parquet"


def build_input() -> list[str]:
    """One row per loan: both models' score deciles and the dev-fitted bin of every candidate feature."""
    df = load_model_input()
    with open(model_path(), "rb") as f:
        m = pickle.load(f)
    bp, feats = m["binning_process"], m["features"]
    bins = pd.DataFrame(bp.transform(df[feats], metric="indices"), columns=feats).add_prefix("bin_")
    sc = pd.read_parquet(scored_path(), columns=["id", "pd", "score", "score_decile"]).rename(
        columns={"pd": "pd_scorecard", "score": "score_scorecard", "score_decile": "dec_scorecard"})
    ch = pd.read_parquet(challenger_scored_path()).rename(columns={"score_decile_challenger": "dec_challenger"})
    out = (df[["id", "sample", "issue_year", "issue_quarter", "bad"]].join(bins)
           .merge(sc, on="id", validate="1:1").merge(ch, on="id", validate="1:1"))
    if len(out) != len(df):
        raise ValueError("score files do not cover the modelling sample: rerun scorecard and challenger")
    out.to_parquet(stability_input_path(), index=False)
    return ["dec_scorecard", "dec_challenger"] + list(bins.columns)


# ---------- stage ----------

def run_stability() -> None:
    cols = build_input()
    con = connect()
    counts = run_sql(con, "06_bin_counts.sql", src=stability_input_path(), cols=", ".join(cols)).df()
    counts["variable"] = counts.variable.str.replace("^(dec|bin)_", "", regex=True)
    level = run_sql(con, "06b_level_by_quarter.sql", src=stability_input_path()).df()

    def by(mask) -> pd.DataFrame:
        return counts[mask].groupby(["variable", "bin"]).n.sum()

    dev = by(counts["sample"] == "dev")
    oot = by(counts["sample"] == "oot")

    # 1. score PSI dev → OOT, and per issue year
    rows = []
    for v in MODELS:
        for label, mask in [("OOT 2015", counts["sample"] == "oot")] + [
                (str(y), counts.issue_year == y) for y in sorted(counts.issue_year.unique()) if y < 2015]:
            p = psi(dev[v], by(mask)[v].reindex(dev[v].index, fill_value=0))
            rows.append({"model": v, "period": label, "psi": p, "status": status(p)})
    score_psi = pd.DataFrame(rows)
    contrib = pd.concat({v: psi_contributions(dev[v], oot[v]) for v in MODELS}, names=["model", "score_decile"])

    # 2. quarterly monitoring view (each quarter vs the whole development sample)
    q_rows = []
    for q in sorted(counts.issue_quarter.unique()):
        cq = by(counts.issue_quarter == q)
        for v in MODELS:
            q_rows.append({"issue_quarter": q, "model": v, "psi": psi(dev[v], cq[v].reindex(dev[v].index, fill_value=0))})
    q_psi = pd.DataFrame(q_rows).pivot(index="issue_quarter", columns="model", values="psi").add_prefix("psi_")
    level = level.set_index("issue_quarter").join(q_psi).reset_index()

    # 3. characteristic PSI for every candidate feature (dev-fitted optbinning bins)
    with open(model_path(), "rb") as f:
        m = pickle.load(f)
    sc_vars = m["variables"]
    feat_rows = []
    for v in m["features"]:
        c = psi_contributions(dev[v], oot[v])
        bt = m["binning_process"].get_binned_variable(v).binning_table.build()
        miss = [int(i) for i, b in bt["Bin"].items() if str(b) == "Missing"]
        c_nm = psi_contributions(dev[v].drop(miss, errors="ignore"), oot[v].drop(miss, errors="ignore"))
        feat_rows.append({"feature": v, "psi": c.psi_term.sum(), "status": status(c.psi_term.sum()),
                          "missing_share_dev": float(c.expected_share.reindex(miss).sum()),
                          "missing_share_oot": float(c.actual_share.reindex(miss).sum()),
                          "psi_excl_missing_bin": c_nm.psi_term.sum(),
                          "in_scorecard": v in sc_vars, "in_challenger": True, "n_bins": len(c)})
    feat_psi = pd.DataFrame(feat_rows).sort_values("psi", ascending=False)

    # 4. characteristic analysis: average points moved by each scorecard variable's drift
    card = pd.read_csv(tables_dir() / "04_scorecard_table.csv")
    ca_rows = []
    for v in sc_vars:
        c = psi_contributions(dev[v], oot[v])
        pts = card[card.variable == v].set_index("bin_index").points
        shift = float(((c.actual_share - c.expected_share) * pts.reindex(c.index)).sum())
        ca_rows.append({"variable": v, "psi": c.psi_term.sum(), "points_shift": shift})
    char = pd.DataFrame(ca_rows).sort_values("points_shift")
    sc_dev = level[level["sample"] == "dev"]
    mean_shift = float(np.average(level.loc[level["sample"] == "oot", "mean_score_scorecard"],
                                  weights=level.loc[level["sample"] == "oot", "n_loans"])
                       - np.average(sc_dev.mean_score_scorecard, weights=sc_dev.n_loans))

    score_psi.to_csv(tables_dir() / "06_score_psi.csv", index=False)
    contrib.reset_index().to_csv(tables_dir() / "06_score_psi_by_decile.csv", index=False)
    feat_psi.to_csv(tables_dir() / "06_feature_psi.csv", index=False)
    char.to_csv(tables_dir() / "06_characteristic_analysis.csv", index=False)
    level.to_csv(tables_dir() / "06_psi_and_level_by_quarter.csv", index=False)

    print("[stability] Score PSI vs development sample (10 dev score-decile bins; "
          f"stable < {ST['stable_below']}, monitor < {ST['monitor_below']})")
    print(score_psi.round(4).to_string(index=False))
    print("\n[stability] Score PSI dev → OOT by decile (1 = riskiest)")
    print(contrib.round(4).to_string())
    print("\n[stability] Feature PSI dev → OOT (dev-fitted bins)")
    print(feat_psi.round(4).to_string(index=False))
    print("\n[stability] Scorecard characteristic analysis: average points moved dev → OOT")
    print(char.round(3).to_string(index=False))
    print(f"[stability] sum of shifts {char.points_shift.sum():+.3f}; actual mean score shift {mean_shift:+.3f}")
    print("\n[stability] By issue quarter: PSI vs dev, actual bad rate vs mean predicted PD")
    print(level.round(4).to_string(index=False))

    _plot_quarterly(level)
    _plot_feature_psi(feat_psi)


# ---------- plots ----------

def _quarter_axis(ax, quarters) -> None:
    ax.set_xticks(range(len(quarters)))
    ax.set_xticklabels([q if q.endswith("Q1") else q[-2:] for q in quarters], fontsize=8)


def _plot_quarterly(level: pd.DataFrame) -> None:
    qs = level.issue_quarter.tolist()
    x = np.arange(len(qs))
    oot_start = qs.index(next(q for q, s in zip(qs, level["sample"]) if s == "oot")) - 0.5
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    for i, (m, label) in enumerate(MODELS.items()):
        a1.plot(x, level[f"psi_{m}"], color=SERIES[i], marker="o", markersize=4, label=label)
    for thr, txt in [(ST["stable_below"], "monitor"), (ST["monitor_below"], "significant shift")]:
        a1.axhline(thr, color=TEXT_2, linewidth=1, linestyle="--")
        a1.text(x[0], thr, f" {txt} ≥ {thr}", fontsize=7, color=TEXT_2, va="bottom")
    a1.set_ylim(0, ST["monitor_below"] * 1.15)
    a1.set_ylabel("Score PSI vs 2012–14")
    a1.set_title("Score stability vs default level, by issue quarter")
    a1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.85))

    a2.plot(x, level.bad_rate * 100, color=TEXT, marker="o", markersize=4, label="Actual bad rate")
    for i, m in enumerate(MODELS):
        a2.plot(x, level[f"mean_pd_{m}"] * 100, color=SERIES[i], marker="o", markersize=4,
                label=f"Mean predicted PD, {MODELS[m].lower() if m == 'scorecard' else 'LightGBM'}")
    a2.set_ylabel("% of loans")
    a2.legend(loc="upper left")
    lo = min(level.bad_rate.min(), level.mean_pd_scorecard.min(), level.mean_pd_challenger.min()) * 100
    hi = level.bad_rate.max() * 100
    a2.set_ylim(np.floor(lo) - 0.5, np.ceil(hi) + 1.5)
    for ax in (a1, a2):
        ax.axvline(oot_start, color="#c4c4c4", linewidth=1)
    a2.text(oot_start + 0.1, a2.get_ylim()[0] + 0.3, "out-of-time 2015 →", fontsize=8, color=TEXT_2)
    _quarter_axis(a2, qs)
    a2.set_xlabel("Issue quarter")
    caption(fig, "Top: PSI of each quarter's score distribution vs all of 2012–14 (10 dev decile bins). "
                 "Bottom: both models fitted on 2012–14 only.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "06_psi_and_level_by_quarter.png")
    plt.close(fig)


def _plot_feature_psi(feat_psi: pd.DataFrame) -> None:
    t = feat_psi.sort_values("psi")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    colors = [SERIES[0] if s else SERIES[1] for s in t.in_scorecard]
    ax.barh(t.feature, t.psi, color=colors, height=0.7)
    for y, (v, nm, ms) in enumerate(zip(t.psi, t.psi_excl_missing_bin, t.missing_share_dev - t.missing_share_oot)):
        note = f"  ({nm:.3f} without the Missing bin)" if abs(ms) > 0.01 and v - nm > 0.02 else ""
        ax.text(v + t.psi.max() * 0.01, y, f"{v:.3f}{note}", va="center", fontsize=7, color=TEXT_2)
    ax.axvline(ST["stable_below"], color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(ST["stable_below"], len(t) - 0.4, f" monitor ≥ {ST['stable_below']}", fontsize=7, color=TEXT_2, va="bottom")
    ax.set_ylim(-0.6, len(t) + 0.2)
    ax.set_xlim(0, max(t.psi.max(), ST["stable_below"]) * 1.6)
    ax.set_xlabel("PSI, 2012–14 → 2015 (dev-fitted bins)")
    ax.set_title("Feature stability, development → out-of-time")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[0], label="Used by scorecard and LightGBM"),
                       Patch(color=SERIES[1], label="Used by LightGBM only")], loc="lower right")
    caption(fig, "Bins: the scorecard's optimal bins fitted on 2012–14, for all 20 candidate features. "
                 "mort_acc was not recorded for part of 2012.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "06_feature_psi.png")
    plt.close(fig)


if __name__ == "__main__":
    run_stability()
