<h1 align="center">Credit risk strategy: where to set the approval cut-off</h1>

<p align="center">
  <em>An end-to-end credit risk study on 589,488 Lending Club loans: vintages, roll rates, a PD scorecard and a
  LightGBM challenger, stability, and an NPV-optimal approval cut-off.</em>
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB">
  <img alt="DuckDB SQL" src="https://img.shields.io/badge/SQL-DuckDB-FFF000">
  <img alt="LightGBM" src="https://img.shields.io/badge/model-LightGBM%20%2B%20scorecard-2370cd">
  <img alt="tests" src="https://img.shields.io/badge/tests-28%20passed-0aac23">
  <img alt="reproducible" src="https://img.shields.io/badge/make%20all-reproducible-555555">
  <a href="https://vladislavsmirnovd.github.io/credit-risk-strategy/"><img alt="live dashboard" src="https://img.shields.io/badge/dashboard-live-f47230"></a>
</p>

> **The 2015 loans returned 4.4% a year after losses, so lending into them pays only if money costs less than
> about 6% a year.** At a 5% cost of funds the best policy is to approve the top 40% of applicants by a LightGBM
> score. At 8%, no cut-off makes money.

<table align="center">
  <tr>
    <td align="center" width="25%"><h2>40%</h2><b>approval rate</b><br><sub>top applicants by LightGBM score, at a 5% cost of funds</sub></td>
    <td align="center" width="25%"><h2>7.4%</h2><b>bad rate</b><br><sub>of approved loans, against 14.9% for the whole 2015 book</sub></td>
    <td align="center" width="25%"><h2>+$12M</h2><b>realised NPV</b><br><sub>on 2015 loans at that cut-off<br>(expected: +$33M)</sub></td>
    <td align="center" width="25%"><h2>0.347</h2><b>out-of-time Gini</b><br><sub>95% CI [0.342, 0.352], against 0.297 for the scorecard</sub></td>
  </tr>
</table>

<p align="center">
  <img src="report/figures/07_npv_curve_by_cost_of_funds.png" width="820"
       alt="Realised NPV of the 2015 book by approval rate at 4%, 5%, 6% and 8% cost of funds">
</p>

**How to read it:** approve the best-scored x% of 2015 applicants and add up what those loans actually paid,
discounted at the lender's cost of funds. Where a curve peaks is the best cut-off. With cheaper money (4%), the
best policy is to approve 65%. At 5%, it is 40%. From 6% upwards, every cut-off loses money.

| Cost of funds | Best approval rate on actual 2015 payments | Bad rate of approved | Realised NPV | What the model alone would approve |
|:---:|:---:|:---:|:---:|:---:|
| 4% | 65% | 10.3% | +$37M | 100% |
| **5%** | **40%** | **7.4%** | **+$12M** | 95% |
| 5.5% | 35% | 6.9% | +$3M | 90% |
| ≥ 6% | nobody | — | — | 85–90% (nobody from 7%) |

<sub>LightGBM score. Full grid 3–10% in <code>report/tables/07_best_cutoff_by_discount_rate.csv</code>. The model's
own expectations are too generous because risk rose in 2015 after it was fitted; see the story below.</sub>

📄 **[Two-page memo to the risk committee](report/memo.md)** · 📝 **[Plain-language notes on every method](NOTES.md)**

---

## Try it: interactive dashboard

<p align="center">
  <a href="https://vladislavsmirnovd.github.io/credit-risk-strategy/"><b>▶ Open the live dashboard</b></a> · runs in the browser, no install · English / Русский · light / dark
</p>

<p align="center">
  <a href="https://vladislavsmirnovd.github.io/credit-risk-strategy/"><img src="docs/img/dashboard_cutoff.png" width="900"
     alt="Dashboard: approval cut-off simulator with cost-of-funds and approval sliders, KPI tiles, NPV curve and return by score band"></a>
</p>

Move the **cost of funds** and the **approval rate**, switch between LightGBM and the scorecard, stress PD, LGD and
acquisition cost. NPV is recomputed in the browser from the 2015 loans' cash flows, so every number matches the study
(the build checks this to within $200 on a $3.6bn book).

<table>
  <tr>
    <td width="50%" valign="top"><b>Scorecard calculator</b>: build an applicant, see the points, the probability of default and the decision.<br><br>
      <img src="docs/img/dashboard_score.png" alt="Scorecard calculator"></td>
    <td width="50%" valign="top"><b>Roll-rate simulator</b>: transition matrix, months-ahead forecast and expected loss with your LGD.<br><br>
      <img src="docs/img/dashboard_roll.png" alt="Roll-rate simulator"></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><b>Models & stability</b>: Gini with intervals, calibration, default level vs forecast and PSI by quarter.<br><br>
      <img src="docs/img/dashboard_models.png" alt="Models and stability"></td>
    <td width="50%" valign="top"><b>Price vs risk</b>: default by score decile and rate tercile, odds ratios across specifications.<br><br>
      <img src="docs/img/dashboard_price.png" alt="Price vs risk"></td>
  </tr>
</table>

<details>
<summary><b>Russian version, dark mode</b></summary>
<br>
<img src="docs/img/dashboard_cutoff_ru_dark.png" alt="Dashboard in Russian, dark mode">
</details>

---

## The story in four charts

<table>
  <tr>
    <td width="50%" valign="top">
      <b>1. Risk rose in 2015, and not because of the mix.</b><br>
      2015 vintages defaulted 14.6–15.4%. Their grade mix implied 12.5–13.1%. The whole rise is within grades
      (+2.0 pp); the mix alone would have lowered it (−0.4 pp).
      <br><br><img src="report/figures/02_vintage_vs_grade_mix.png" alt="Actual vintage default vs grade-mix expectation">
    </td>
    <td width="50%" valign="top">
      <b>2. The stability check did not see it.</b><br>
      Score PSI from 2012–14 to 2015 is 0.001–0.002 ("stable"). Applicants <i>looked</i> the same but
      <i>behaved</i> worse: both models under-predict 2015 by ~1.5 pp while ranking it just as well.
      <br><br><img src="report/figures/06_psi_and_level_by_quarter.png" alt="PSI by quarter and predicted vs actual bad rate">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <b>3. LightGBM beats the scorecard, and it is not luck.</b><br>
      Gini +0.050 [+0.047, +0.053] in a 1,000-sample paired bootstrap. About four-fifths of the gain comes from
      extra variables, one-fifth from the model's form. At the same approval rate it earns 0.2–0.3 pp a year more.
      <br><br><img src="report/figures/05_challenger_vs_scorecard.png" alt="Gini difference bootstrap and calibration">
    </td>
    <td width="50%" valign="top">
      <b>4. Price carries risk the score misses.</b><br>
      At equal score, the dearest third of loans defaults more in every decile. Each +1 pp of rate raises the odds of
      default ×1.03 (LightGBM) to ×1.08 (scorecard). Repricing the same sub-grade did not move defaults, so this is
      mostly information, not the price causing default.
      <br><br><img src="report/figures/08_bad_rate_by_decile_and_rate.png" alt="Bad rate by score decile and interest-rate tercile">
    </td>
  </tr>
</table>

## How the study is built

```mermaid
flowchart LR
    A[(Lending Club<br>2012–2015<br>589k loans)] --> B[1 · Sample<br>36-month loans<br>dev 2012–14 · test 2015]
    U[(UCI credit cards<br>30k accounts)] --> R[3 · Roll rates<br>Markov matrix<br>6-month loss]
    B --> V[2 · Vintages]
    B --> S[4 · Scorecard<br>WoE logit]
    B --> L[5 · LightGBM<br>challenger]
    S --> P[6 · Stability<br>PSI]
    L --> P
    S --> N[7 · NPV<br>cut-off by<br>cost of funds]
    L --> N
    N --> X[8 · Price vs risk<br>adverse selection]
    X --> M[/Memo · README ·<br>live dashboard/]
```

| Step | Question | Key result |
|---|---|---|
| 1 · Data | Which loans, which outcome, which split? | 36-month loans with a final status; bad = charged off; 13.2% (2012–14) vs 14.9% (2015) |
| 2 · Vintages | How fast does each quarterly cohort default? | 2015Q2 worst: 15.4% at month 36; ~30% of defaults by month 12, ~75% by month 24 |
| 3 · Roll rates | How do card accounts move between arrears buckets? | 90+ forecast 2.7% vs 3.1% actual; 6-month expected loss 4.7% of balances |
| 4 · Scorecard | A transparent PD model | 9 WoE variables, 600 points at 50:1 odds, 20 points to double; Gini 0.297 |
| 5 · Challenger | Is gradient boosting really better? | Gini 0.347; lift +0.050, interval excludes zero |
| 6 · Stability | Did the population shift? | Score PSI ≤ 0.002; level drift invisible to PSI |
| 7 · NPV | Which cut-off maximises NPV? | Depends on cost of funds far more than on PD, LGD or acquisition cost |
| 8 · Price vs risk | Adverse selection or moral hazard? | Price informative at equal score; observational data cannot separate the two |

<details>
<summary><b>More charts</b></summary>
<br>

| | |
|---|---|
| <img src="report/figures/07_return_by_score_band.png" alt="Return by score band"> | <img src="report/figures/07_sensitivity_tornado.png" alt="Sensitivity tornado"> |
| Expected vs realised annual return of every 5% score band | ±20% on each assumption: the cost of funds dominates |
| <img src="report/figures/02_vintage_curves.png" alt="Vintage curves"> | <img src="report/figures/03_roll_rate_matrix.png" alt="Roll-rate matrix"> |
| Cumulative default by month on book, quarterly vintages | Monthly transitions between arrears buckets (credit cards) |
| <img src="report/figures/04_calibration.png" alt="Calibration"> | <img src="report/figures/08_price_coefficient.png" alt="Price coefficient"> |
| Scorecard calibration by decile, 2012–14 vs 2015 | Price effect at equal score across specifications |

</details>

<details>
<summary><b>Design choices</b></summary>
<br>

- **No leakage.** Only fields known at application enter the models. Post-issue payment fields are used only to
  measure outcomes. `tests/test_leakage.py` enforces this.
- **Independent score.** Lending Club's own grade and interest rate never enter either model; they are used only
  in step 8.
- **Out of time.** Every fitting decision (binning, feature choice, early stopping, calibration) uses 2012–14.
  2015 is only measured.
- **Intervals, not point estimates.** Gini and model comparisons use a 1,000-sample paired bootstrap; regression
  coefficients carry 95% intervals.
- **SQL for aggregation.** All aggregation runs as numbered DuckDB SQL files in `sql/`; pandas only feeds the models.
- **Assumptions in one place.** Cost of funds, LGD floor, acquisition cost, thresholds and seeds live in `config.yaml`.

</details>

<details>
<summary><b>How to run</b></summary>
<br>

Requirements: Python 3.11 (or [uv](https://github.com/astral-sh/uv)) and a Kaggle API key at
`~/.kaggle/kaggle.json` (the Lending Club file is ~400 MB). About 2 minutes on a laptop after the download,
peak RAM about 2 GB.

```bash
make all            # venv + pinned packages, download data, run tests, run all eight steps + dashboard
make test           # unit tests: leakage, PSI, NPV formulas, price-effect regression
make npv            # any single step: sample_analysis, vintages, roll_rates, scorecard,
                    # challenger, stability, npv, adverse_selection, dashboard
```

Or step by step: `.venv/bin/python -m src.pipeline scorecard challenger`.

```
├── config.yaml          all assumptions
├── sql/                 numbered DuckDB queries, one per aggregation
├── src/                 one module per step + pipeline.py
├── tests/               leakage, PSI, NPV, scorecard, challenger, price effect, dashboard
├── docs/index.html      interactive dashboard (one self-contained page, built by src/dashboard.py)
└── report/
    ├── memo.md          recommendation to a risk committee
    ├── figures/         every chart, named by step (07_*.png)
    └── tables/          every table as CSV
```

</details>

<details>
<summary><b>Data and limitations</b></summary>
<br>

**Data**
- Lending Club accepted loans 2007–2018 ([Kaggle: wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club)):
  36-month loans issued 2012–2015 with a final status, 589,488 loans.
- Default of Credit Card Clients, Taiwan 2005 ([UCI #350](https://archive.ics.uci.edu/dataset/350)): 30,000
  accounts. Used for roll rates because Lending Club has no monthly payment history.

Raw and processed data are never committed; `make data` downloads them.

**Limitations**
1. Default timing and cash flows are approximate (no monthly payment history), and prepayment is not in expected NPV.
2. No reject inference: the models only saw loans Lending Club approved.
3. A benign US economy, 2012–2015: no downturn is tested, and the 2015 drift shows how fast calibration can slip.

</details>
