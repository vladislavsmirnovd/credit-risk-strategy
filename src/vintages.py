"""Stage 2: vintage analysis — cumulative default curves by issue quarter."""
from __future__ import annotations

import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap

from src.common import CFG, connect, figures_dir, loans_parquet, run_sql, tables_dir
from src.plotting import SERIES, TEXT, TEXT_2, caption, plt

# Ordinal blue ramp (light -> dark), lightest step still readable on white.
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]


def run_vintages() -> None:
    con = connect()
    term = CFG["data"]["term_months"]
    curves = run_sql(con, "02_vintages.sql", loans=loans_parquet(), term=term).df()
    summary = run_sql(con, "02b_vintage_summary.sql", loans=loans_parquet()).df()
    curves.to_csv(tables_dir() / "02_vintage_curves.csv", index=False)
    summary.to_csv(tables_dir() / "02_vintage_mob_12_24_36.csv", index=False)

    # Consistency check: cumulative default at the last MOB must equal the quarter's bad rate.
    end = curves[curves.mob == term].set_index("issue_quarter")["cum_default_rate"]
    gap = (end - summary.set_index("issue_quarter")["cum_def_mob36"]).abs().max()
    if gap > 1e-4:
        raise ValueError(f"Vintage curve at MOB {term} does not match bad rate (max gap {gap:.5f})")

    with __import__("pandas").option_context("display.width", 200, "display.max_columns", 20):
        print("\n[vintages] Cumulative default at MOB 12/24/36, grade mix, mix-expected bad rate")
        print(summary.to_string(index=False))

    worst = summary.loc[summary.cum_def_mob36.idxmax()]
    best = summary.loc[summary.cum_def_mob36.idxmin()]
    print(f"\n[vintages] Worst vintage: {worst.issue_quarter} ({worst.cum_def_mob36:.2%} at MOB {term}); "
          f"best: {best.issue_quarter} ({best.cum_def_mob36:.2%})")

    _plot_curves(curves, summary, term)
    _plot_mix(summary)


def _plot_curves(curves, summary, term: int) -> None:
    quarters = list(summary.issue_quarter)
    cmap = LinearSegmentedColormap.from_list("vint", RAMP, N=len(quarters))
    colors = [cmap(i) for i in range(len(quarters))]

    fig, ax = plt.subplots(figsize=(9, 5))
    for q, c in zip(quarters, colors):
        d = curves[curves.issue_quarter == q]
        ax.plot(d.mob, d.cum_default_rate * 100, color=c, linewidth=1.6)

    worst = summary.loc[summary.cum_def_mob36.idxmax(), "issue_quarter"]
    best = summary.loc[summary.cum_def_mob36.idxmin(), "issue_quarter"]
    for q, tag in [(worst, "worst"), (best, "best")]:
        y = curves[(curves.issue_quarter == q) & (curves.mob == term)].cum_default_rate.iloc[0] * 100
        ax.annotate(f"{q} ({tag}) {y:.1f}%", xy=(term, y), xytext=(term + 0.6, y),
                    va="center", fontsize=8, color=TEXT)

    ax.set_xlim(0, term + 10)
    ax.set_xticks([1, 6, 12, 18, 24, 30, 36])
    ax.set_ylim(0, None)
    ax.set_xlabel("Months on book")
    ax.set_ylabel("Cumulative default rate, %")
    ax.set_title("Cumulative default rate by issue quarter, 36-month loans")

    norm = BoundaryNorm(np.arange(len(quarters) + 1) - 0.5, cmap.N)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax, ticks=range(0, len(quarters), 2), fraction=0.035, pad=0.02)
    cb.ax.set_yticklabels(quarters[::2], fontsize=7, color=TEXT_2)
    cb.ax.invert_yaxis()
    cb.outline.set_visible(False)
    cb.set_label("Issue quarter (later = darker)", fontsize=8, color=TEXT_2)

    caption(fig, "Default month approximated as last payment + 1 (Lending Club gives no charge-off date); "
                 "real charge-off is ~4–5 months later.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "02_vintage_curves.png")
    plt.close(fig)


def _plot_mix(summary) -> None:
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(x, summary.cum_def_mob36 * 100, color=SERIES[0], marker="o", markersize=4,
            label="Actual cumulative default at MOB 36")
    ax.plot(x, summary.mix_expected_bad_rate * 100, color=SERIES[1], marker="s", markersize=4,
            label="Expected from grade mix at 2012–14 grade bad rates")
    ax.set_xticks(x, summary.issue_quarter, rotation=60)
    ax.set_ylim(0, None)
    ax.set_ylabel("Default rate, %")
    ax.set_title("Actual vintage default vs default implied by the grade mix")
    ax.legend(loc="lower left")
    caption(fig, "Gap between the lines = change in risk within grades, not explained by the grade mix.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "02_vintage_vs_grade_mix.png")
    plt.close(fig)


if __name__ == "__main__":
    run_vintages()
