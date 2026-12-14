"""Stage 1: build the analysis sample with DuckDB and print key numbers."""
from __future__ import annotations

from src.common import CFG, connect, loans_parquet, path, run_sql, sql_list, tables_dir


def build_sample() -> None:
    raw = path("lc_raw_file")
    if not raw.exists():
        raise FileNotFoundError(f"{raw} missing: run `make data` first.")
    d = CFG["data"]
    con = connect()
    run_sql(
        con, "01_sample.sql",
        raw=str(raw),
        out=loans_parquet(),
        term=d["term_months"],
        start=d["issue_start"],
        end=d["issue_end"],
        bad_list=sql_list(d["bad_statuses"]),
        good_list=sql_list(d["good_statuses"]),
        dev_years=", ".join(map(str, d["dev_years"])),
        oot_years=", ".join(map(str, d["oot_years"])),
    )

    status = con.execute("SELECT * FROM status_log ORDER BY n_rows DESC").df()
    status.to_csv(tables_dir() / "01_status_log.csv", index=False)
    n_window = int(status["n_rows"].sum())
    n_dropped = int(status.loc[status.outcome_class == "dropped", "n_rows"].sum())
    print(f"\n[prep] 36m loans issued {d['issue_start']}..{d['issue_end']}: {n_window:,}")
    print(status.to_string(index=False))
    print(f"[prep] Dropped (status neither good nor bad): {n_dropped:,} rows "
          f"({n_dropped / n_window:.2%})")

    summary = run_sql(con, "01b_sample_summary.sql", loans=loans_parquet()).df()
    summary.to_csv(tables_dir() / "01_counts_by_year.csv", index=False)
    print("\n[prep] Rows and bad rate by issue year")
    print(summary.to_string(index=False))

    dq = run_sql(con, "01c_data_quality.sql", loans=loans_parquet()).df()
    dq.T.rename(columns={0: "value"}).to_csv(tables_dir() / "01_data_quality.csv")
    print("\n[prep] Data quality")
    print(dq.T.rename(columns={0: "value"}).to_string())


def analyse_sample() -> None:
    """Stage 1 analysis: how the borrower book and its risk moved between 2012 and 2015."""
    import numpy as np

    from src.common import figures_dir
    from src.plotting import SERIES, TEXT_2, caption, plt

    con = connect()
    loans = loans_parquet()
    tables = {
        "01_profile_by_year": "01d_profile_by_year.sql",
        "01_bad_rate_by_grade_year": "01e_bad_rate_by_grade_year.sql",
        "01_mix_decomposition": "01f_mix_decomposition.sql",
        "01_by_quarter": "01g_by_quarter.sql",
        "01_bad_rate_by_fico": "01h_bad_rate_by_fico.sql",
        "01_bad_rate_by_grade_sample": "01i_bad_rate_by_grade_sample.sql",
    }
    out = {}
    for name, sql in tables.items():
        out[name] = run_sql(con, sql, loans=loans).df()
        out[name].to_csv(tables_dir() / f"{name}.csv", index=False)

    with __import__("pandas").option_context("display.width", 200, "display.max_columns", 30):
        print("\n[analysis] Profile by issue year")
        print(out["01_profile_by_year"].set_index("issue_year").T.to_string())
        g = out["01_bad_rate_by_grade_year"]
        print("\n[analysis] Bad rate by grade x year")
        print(g.pivot(index="grade", columns="issue_year", values="bad_rate").to_string())
        print("\n[analysis] Share of loans by grade x year")
        print(g.pivot(index="grade", columns="issue_year", values="share_of_year").to_string())
        print("\n[analysis] Dev -> OOT bad-rate change: grade mix vs within-grade")
        print(out["01_mix_decomposition"].to_string(index=False))
        print("\n[analysis] Bad rate by FICO band, dev vs OOT")
        print(out["01_bad_rate_by_fico"].to_string(index=False))
        print("\n[analysis] By issue quarter")
        print(out["01_by_quarter"].to_string(index=False))

    # Figure: bad rate by issue quarter | bad rate by grade, dev vs OOT (two panels, one axis each).
    q = out["01_by_quarter"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(q))
    ax1.plot(x, q["bad_rate"] * 100, color=SERIES[0], marker="o", markersize=4)
    ax1.set_xticks(x, q["issue_quarter"], rotation=60)
    ax1.set_ylabel("Bad rate, %")
    ax1.set_title("Bad rate by issue quarter, 36-month loans")
    lo, hi = q["bad_rate"].min() * 100, q["bad_rate"].max() * 100
    ax1.set_ylim(np.floor(lo) - 1, np.ceil(hi) + 1)
    ax1.axvspan(len(q) - 4.5, len(q) - 0.5, color="#f2f2f2", zorder=0)
    ax1.text(len(q) - 2.5, np.ceil(hi) + 0.8, "OOT (2015)", ha="center", va="top", fontsize=8, color=TEXT_2)

    gp = out["01_bad_rate_by_grade_sample"].pivot(index="grade", columns="sample", values="bad_rate")
    xg = np.arange(len(gp))
    w = 0.38
    for i, (col, label) in enumerate([("dev", "Dev 2012–14"), ("oot", "OOT 2015")]):
        ax2.bar(xg + (i - 0.5) * (w + 0.02), gp[col] * 100, width=w, color=SERIES[i], label=label)
    ax2.set_xticks(xg, gp.index)
    ax2.set_xlabel("LC grade")
    ax2.set_ylabel("Bad rate, %")
    ax2.set_title("Bad rate by grade")
    ax2.legend(loc="upper left")
    caption(fig, "Lending Club accepted loans, 36-month term, issued 2012–2015, matured by 2018Q4. "
                 "Bad = Charged Off / Default.")
    fig.tight_layout()
    fig.savefig(figures_dir() / "01_bad_rate_by_quarter_and_grade.png")
    plt.close(fig)
    print(f"\n[analysis] Figure saved: {figures_dir() / '01_bad_rate_by_quarter_and_grade.png'}")


if __name__ == "__main__":
    build_sample()
    analyse_sample()
