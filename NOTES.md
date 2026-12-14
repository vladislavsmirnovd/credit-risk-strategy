# NOTES — methods, decisions and interview prep

Plain-language notes, written stage by stage as the pipeline is built.
Every number below comes from `make all`; tables are in `report/tables/`.

---

## Stage 1 — Data preparation

**What was built.** `sql/01_sample.sql` reads the 2.2M-row Lending Club CSV directly with DuckDB
(every column as text, then explicit `TRY_CAST`, because the raw file has footer rows and mixed types),
filters to the analysis sample and writes `data/processed/loans.parquet`. Runtime ≈ 5 s, peak RAM ≈ 1.9 GB.

**Key numbers.**

| Issue year | Sample | Loans | Bads | Bad rate |
|---|---|---:|---:|---:|
| 2012 | dev | 43,470 | 5,903 | 13.6% |
| 2013 | dev | 100,422 | 12,378 | 12.3% |
| 2014 | dev | 162,570 | 22,315 | 13.7% |
| 2015 | OOT | 283,026 | 42,132 | 14.9% |
| **Total** | | **589,488** | **82,728** | **14.0%** |

- 589,635 36-month loans were issued in 2012–2015. **147 (0.02%) were dropped** because their status is
  neither good nor bad (72 Current, 61 Late 31–120, 9 In Grace, 5 Late 16–30). They were still open at
  the snapshot. That is consistent with Dec-2015 loans maturing exactly at the 2018Q4 cut.
- No "Does not meet the credit policy" rows fall in the window. Those statuses only exist for 2007–2011.
- Outcomes on bads: mean LGD = **0.89** (median 0.91). Lending Club recovers very little after
  charge-off, so the 0.6 LGD floor in config does not bind. Mean months on book at default = **18**
  (10th/50th/90th percentile 7/17/31).

**Data issues found (reported, not hidden).**
1. `mort_acc` is missing for 6,025 loans, **all issued in 2012** (14% of that year). LC did not report
   the field then. The scorecard handles it through a separate "missing" bin; LightGBM handles it natively.
2. `emp_length` is missing for 35,330 loans (6%), rising from 4% in 2012 to 6.7% in 2015. It is kept as its own category.
3. 424 bads made **no payment at all** (`last_pymnt_d` is null). They are assigned default at MOB 1.
4. 869 bads have a last payment *after* month 36 (they kept paying late, past maturity). Their MOB at
   default is capped at 36.
5. 2 bads have EAD ≤ 0 (principal fully repaid but still charged off on fees/interest). Their LGD is null
   and they are excluded from the LGD mean.

**Decisions.**
- *Default timing is approximate.* LC gives no charge-off date, so `mob_at_default = months(issue → last
  payment) + 1`. In reality charge-off happens about 4–5 months after the last payment (120+ days past due).
  So this proxy marks the **last month the borrower was performing**, not the accounting default date. The
  vintage curves are therefore shifted left by a few months, but their shape and ranking are unaffected.
- *EAD* = funded − principal received. *LGD* = 1 − net recoveries / EAD, clipped to [0, 1].
  *Realised profit* = total paid − funded (before acquisition cost).
- The leakage test (`tests/test_leakage.py`) asserts that no post-issue column or `hardship_*` /
  `settlement_*` field is in any feature list, and that LC pricing (int_rate, grade, sub_grade) is
  excluded from the scorecard features.

**What the data says.**
- Bad rate dev → OOT rose by +1.64 pp. Splitting it shows a grade-mix effect of −0.39 pp and a
  within-grade effect of +2.03 pp. *Mix vs rate decomposition* is a standard way to ask: did we lend to
  riskier people, or did the same people become riskier? Here it is the second: the same grade, and the
  same FICO band, defaults more often in 2015.
- At the same time the average interest rate fell from 13.4% (2013) to 11.3% (2015). Return on funded
  principal fell from 11.1% to 6.6%.
- This is **concept drift** (the link between features and default changed), not **population drift**
  (who applies changed). PSI only catches population drift, so a stable PSI does not prove a stable model.
- Unit economics: a good loan earns about $1.8k, a bad one loses about $4.7k, so the break-even PD is about 26%.

**Interview Q1 — why 36-month loans from 2012–2015, and why 2015 as OOT?**
- *Complete outcomes.* The data snapshot is end of 2018. A 36-month loan issued by Dec-2015 has
  reached maturity by Dec-2018, so every loan is finished: it either paid off or charged off. Including
  2016+ loans, or 60-month loans, would mean many loans are still "Current". Dropping them biases the bad
  rate (survivors look good, fast defaulters are overrepresented). Mixing 36m and 60m terms would also mix
  two different risk and cash-flow profiles.
- *Why start in 2012.* Pre-2012 volume is small, has old credit-policy variants and missing fields, and
  is still close to the 2008–09 crisis.
- *Why 2015 as OOT.* A model is always used on *future* applicants. Testing it on a later, untouched
  year shows how it holds up when the population and macro conditions drift. That is a harder and
  more honest test than a random split, where train and test come from the same months. 2015 is the
  latest fully matured year, and the OOT bad rate is indeed higher (14.9% vs 13.2% in dev).

---

## Stage 2 — Vintage analysis

**What was built.** `sql/02_vintages.sql` gives, for every issue quarter (vintage) and every month on book
(MOB) 1–36, the share of that quarter's loans that had defaulted by that month. The denominator is all loans
issued in the quarter. `sql/02b_vintage_summary.sql` takes MOB 12/24/36 plus the quarter's grade mix.
Check built into the code: the curve at MOB 36 equals the quarter's bad rate.

**The three sentences.**
1. *Worst and best.* The worst vintage is **2015Q2 (15.4% cumulative default at MOB 36)** and the best is
   **2013Q4 (11.9%)**. All four 2015 quarters and 2014Q4 sit at the top (14.5–15.4%), and 2013 sits at the bottom (11.9–12.8%).
2. *Drift.* Risk fell through 2013, then rose steadily from 2014Q1. The gap is already visible at MOB 12
   (2013Q4 3.5% vs 2015Q4 4.9%), so a lender would have seen it about a year after booking, not three years later.
3. *Link to grade mix.* The drift is **not** a grade-mix story. Pricing each quarter's grade mix at
   2012–14 grade bad rates predicts 12.5–13.1% for 2015, but the actual is 14.6–15.4% (+1.6 to +2.3 pp).
   Meanwhile the share of A/B loans in 2015Q4 was the *highest* since 2012 (61%) and the average rate the
   *lowest* (11.0%). The same grade simply meant more risk in late vintages.

**Other observations.**
- Shape: an S-curve. Few defaults in the first 6 months, the steepest climb at MOB 8–20, flattening after
  MOB 24 as balances amortise and the weakest borrowers have already gone. About 30% of lifetime defaults
  happen by MOB 12 and about 75% by MOB 24, for every vintage. So MOB 12 and MOB 24 are good early readings
  of a vintage's final loss.
- 2012 vintages also ran 1.7–2.2 pp *above* their grade-mix expectation, and 2013 ran below it. LC's grade
  scale was not stable over time. This is one more reason to build an independent score rather than rely on LC grades.
- Caveat: default month is a proxy (last payment + 1), so curves are shifted about 4–5 months earlier than
  real charge-off dates. Level at MOB 36 and the ranking of vintages are unaffected.

**Interview Q4 (part 1) — how to read a vintage chart.**
A vintage is a group of loans booked in the same period. The chart puts *age* (months on book) on the x-axis,
not calendar time, so loans are compared at the same stage of life. Things to look for:
- **Level:** which curves sit higher. Those cohorts are riskier.
- **Slope early on:** a steep start means early defaults, often a sign of fraud or weak underwriting.
- **Spread over time:** if later (darker) vintages sit above earlier ones at the same MOB, credit quality is
  deteriorating. That is the case here, from 2014Q1.
- **Where curves flatten:** that tells you when most of the loss is in, and how long to wait before judging a vintage.
Because every vintage is compared at the same age, the vintage view separates "we booked worse loans"
from "the book is simply older". A calendar-time default rate mixes the two.

---

## Stage 3 — Roll rates and loss forecast (UCI credit cards)

**What was built.** `sql/03_roll_status.sql` turns the 30,000-card panel into one row per card × month
(April = `PAY_6` … September = `PAY_0`) with a bucket: ≤0 → Current, 1 → 30, 2 → 60, ≥3 → 90+.
`sql/03b_transitions.sql` counts transitions between consecutive months. Rows are normalised to a 4×4 matrix P.
Forecast: `d · P^k` with 90+ made absorbing. Code: `src/roll_rates.py`. Tests: `tests/test_roll_rates.py`.

**Key numbers (four buckets, all five month pairs pooled).**

| From \ to | Current | 30 | 60 | 90+ |
|---|---:|---:|---:|---:|
| Current (n=131,792) | 93.9% | 1.4% | 4.7% | 0.0% |
| 30 (n=34) | 0.0% | 100% | 0.0% | 0.0% |
| 60 (n=16,297) | 25.3% | 10.3% | 58.0% | 6.3% |
| 90+ (n=1,877) | 10.7% | 8.1% | 28.2% | 53.1% |

- 6-month expected loss on September balances (LGD = 0.6): **3.1% of balances (NT$48.2M of NT$1.54bn)**
  in the four-bucket version. Robustness version (30 and 60 merged): **4.7% (NT$72.3M)**. See the data problem below.
  About 0.9 pp of either figure is balances that are *already* 90+ in September.
- Backtest (P from April→July, forecast September from July). The like-for-like 90+ measure ("ever reached 90+
  Jul–Sep") is forecast 2.7% vs actual 3.1% (−0.5 pp). The 30 and 60 buckets miss by 12 and 3 pp, because of
  the coding break below.

**Data problem found (reported, not hidden).**
Code 1 ("one month late") almost never appears April–August (0, 0, 2, 4, 28 cards) but appears for 3,688 cards
in September. September also behaves differently on every roll rate: Current → 30 is 7.2% (≈0% before),
60 → Current cure drops to 10% (26–34% before), and 90+ stays 40% (50–66% before). The UCI documentation
does not explain it. The months are coded differently, so:
- row "30" of P rests on 34 transitions and comes out as 100% "stay in 30", which is an artificial trap state.
  In the forecast, NT$100.7M of September "30" balances therefore *never* roll to 90+, and the four-bucket EL of 3.1% is understated;
- any backtest that ends in September mostly measures the coding break, not the method.

What was done about it, openly and next to the four-bucket output, never replacing it:
1. *Robustness variant:* merge 30 and 60 into one "30–60" bucket. This is an exact recoding of the same counts and
   neutralises the code-1 problem. EL = 4.7%.
2. *Consistent-window backtest:* estimate P on April→June only and forecast August from June. All of those months
   share one coding. Result: 90+ ever forecast 2.2% vs actual 2.8% (−0.6 pp); 30–60 forecast 10.2% vs
   actual 13.2% (−3.0 pp).
3. *Like-for-like 90+ comparison:* with 90+ absorbing, `d·P^k` counts everyone who *ever* reached 90+. The observed
   September stock in 90+ is smaller because about half of 90+ cards move back down each month. Comparing the
   forecast with the stock would wrongly look like an over-forecast (+1.1 pp). The fair comparison is "ever 90+".

**What the backtests say about the method.** Even on consistent months the chain *under*-forecasts, because
the book was deteriorating month by month: Current → 60 rose 3.2% → 4.6% → 6.1% from April to July, and
60 → 90+ rose 4.8% → 7.6%. A Markov roll-rate model assumes P is constant over time (time-homogeneous). When
the portfolio trend is worsening, a matrix fitted on past months is too optimistic. In practice the fix is to
re-estimate P every month on a rolling window and stress the roll rates.

**Interview Q4 (part 2) — how to read a roll-rate matrix.**
Each row is "where accounts in this bucket are next month". Rows sum to 100%.
- **Diagonal** = stay in the same bucket. Right of the diagonal = **roll forward** (getting worse). Left of it =
  **cure** (catching up on payments).
- The most watched cells are the forward rolls on the path to loss: Current → 30, 30 → 60, 60 → 90+.
  Multiplying them gives the "flow rate", the share of today's current balances that reach write-off.
- **Absorbing 90+**: for a loss forecast we treat 90+ as default, as Basel's 90-days-past-due rule does, so
  once there an account stays there. Then row k of `P^6`, last column, is the probability that an account
  in bucket k reaches default within 6 months. Multiply by balances and LGD to get expected loss.
- Two assumptions to state: (1) **Markov**: next month depends only on the current bucket, not on history.
  (2) **time-homogeneity**: P is constant. Both are approximations. The backtest here shows the second one failing
  when the trend changes.

---

## Stage 4 — PD scorecard

**What was built.** `src/scorecard.py`, with input from `sql/04_model_input.sql`.
1. 20 candidate features: the allowed list without `int_rate`, `grade`, `sub_grade`. `emp_length` is converted
   to years.
2. `optbinning.BinningProcess` on 2012–14 only. Monotonic bad-rate trend is forced where it makes business sense:
   FICO, income, credit history, mortgages and employment go down; DTI, revolving utilisation, inquiries,
   delinquencies and loan amount go up. Other variables pick their own trend.
3. Keep IV ≥ 0.02. Then drop one of each pair with |corr(WoE)| > 0.7, keeping the higher IV.
4. Logistic regression (statsmodels) on WoE values. Rule: every coefficient must be negative, because with
   WoE = ln(good share / bad share) a positive coefficient means collinearity flipped the sign. Then drop the
   variable and refit. No variable had to be dropped.
5. Points: factor = 20 / ln 2 = 28.85, offset = 600 − 28.85·ln 50 = 487.12. Each bin's points =
   offset/n − factor·(β·WoE + β₀/n). Summing a loan's points gives offset + factor·ln(good:bad odds).
   The code *proves* the CSV is the model: it re-scores every loan from the table and checks that the gap is < 1e-6.

**Key numbers.**

| | Development 2012–14 | Out-of-time 2015 |
|---|---:|---:|
| Loans | 306,462 | 283,026 |
| Actual bad rate | 13.25% | 14.89% |
| Mean predicted PD | 13.25% | 13.17% |
| **Gini** | 0.293 | **0.297 [0.292, 0.302]** |
| KS | 0.211 | 0.212 |
| Brier | 0.111 | 0.123 |

- **9 variables** (116 bins): FICO (IV 0.136), annual income (0.089), DTI (0.049), mortgage accounts (0.045),
  home ownership (0.039), inquiries in 6 months (0.028), revolving utilisation (0.022), purpose (0.022),
  credit history length (0.021). `fico_range_high` was dropped (WoE correlation 1.00 with `fico_range_low`).
  10 variables were dropped for IV < 0.02.
- **Ranking holds out of time.** OOT Gini equals dev Gini. The model is not overfitted, and it ranks 2015
  borrowers as well as 2012–14 ones.
- **Calibration does not hold out of time.** On dev, predicted vs actual by decile is within ±0.9 pp. On OOT,
  PD is *under*-predicted in every decile by 0.2–2.6 pp (on average 13.2% predicted vs 14.9% actual). This is
  the concept drift found in Stages 1–2: the same profile defaults more often in 2015. It is within "a few points",
  but systematically one-sided. By design nothing is fitted on 2015, so it is **not** recalibrated on 2015. The memo
  recommends recalibrating the intercept on recent vintages before use.
- Score range 490–603 (mean 545). The low end is high-risk, and 600 is the 50:1 odds anchor that few LC borrowers reach.

**Decisions and gotchas.**
- *Missing values.* optbinning's default is WoE = 0 for missing values at transform time, which silently ignores the
  learned "Missing" bin. It is set to `metric_missing="empirical"`, so a missing `mort_acc` (all 2012) gets the WoE
  of its own bin. That bin's bad rate is 13.2%, almost the average.
- *Unseen categories.* One 2015 loan has `purpose = educational`, which never appears in dev. It is scored at WoE 0
  (average risk), and the scorecard table has an explicit "unknown category" row for each categorical variable,
  so the rule is visible rather than hidden.
- *Why Gini is only about 0.30.* (1) LC's own pricing (int_rate, grade) is excluded on purpose. (2) The population
  is already **accepted** loans, so LC rejected the worst applicants and the range of risk is truncated
  (reject-inference problem). (3) Only basic bureau attributes are available. A typical application scorecard on
  a full through-the-door population scores 0.40–0.60.

**Interview Q2 — what are WoE and IV, and why a logistic scorecard when LightGBM may score higher?**
- **WoE (weight of evidence)** of a bin = ln(share of all goods in that bin / share of all bads in that bin).
  Positive means safer than average, negative riskier, zero average. Replacing a raw value with its bin's WoE
  (a) turns any shape of relationship into a straight line on the log-odds scale, which is exactly what logistic
  regression needs, (b) handles missing values and outliers as ordinary bins, (c) puts all variables on one scale.
- **IV (information value)** = Σ over bins of (good share − bad share) · WoE. It measures how well one variable
  separates goods from bads on its own. Rule of thumb: < 0.02 useless, 0.02–0.1 weak, 0.1–0.3 medium, > 0.3
  strong (and > 0.5 is suspicious, often leakage). Here FICO is medium and the rest weak, which is normal for a pre-screened population.
- **Why logistic.** Every point is explainable: "DTI above 33 gives 50 points vs 60 for an average applicant". That gives reason codes
  for adverse-action notices (ECOA / Reg B in the US, GDPR "right to explanation" in the EU). Monotonic bins
  match business intuition, and the model is easy to validate, monitor and implement in a decision engine.
  Regulators and model-risk teams (SR 11-7) accept it readily. A black box needs extra explainability
  tooling and validation effort, so it must earn its place with a clear, robust gain. That is what Stage 5 tests.

**Interview Q3 (part 1) — what do Gini and KS measure, and what values are good?**
- **Gini = 2·AUC − 1.** AUC is the probability that a randomly chosen bad gets a riskier score than a randomly
  chosen good. Gini 0 is random, 1 is perfect. It measures **ranking** only, not whether PDs are right.
  Application scorecards are typically 0.40–0.60, behavioural scorecards 0.60–0.80. Above 0.85 is suspicious (leakage).
- **KS** = the largest gap between the cumulative score distributions of bads and goods, i.e. the best single
  cut-off's separation. Typical 0.20–0.50. Here 0.21.
- **Brier** = mean squared error of PD. It mixes ranking and calibration, so it is lower if PDs are right.
- **Calibration plot**: ranking can be perfect while PDs are wrong (as here on OOT). Pricing and NPV need *right*
  PDs, not just ordered ones, so calibration is checked separately.
- **Bootstrap CI**: resample the 283k OOT loans with replacement 1,000 times, recompute Gini, take the 2.5% and
  97.5% quantiles. It shows how much Gini would wobble from sampling alone: ±0.005 here.

## Stage 5 — LightGBM challenger

**What was built.** `src/challenger.py`.
1. Same 20 candidate features as the scorecard, raw values (no WoE). Categorical levels are fixed on dev; a level
   first seen in 2015 (`ND`, 311 loans) becomes missing, which is the same "no information" rule as WoE 0.
2. Time-based early stopping: trees grown on 2012–13, logloss watched on 2014 → 302 trees. The final model is
   refit on all of 2012–14 with 302 trees, so it sees the same data as the scorecard. 2015 is never used to fit.
3. Paired bootstrap: 1,000 resamples of the 2015 loans, each scored by both models on the same rows, Gini
   difference per resample, 2.5%/97.5% quantiles.
4. Ablations to explain the lift: LightGBM without `addr_state`; LightGBM on the scorecard's 9 variables only.

**Key numbers (OOT 2015).**

| | Scorecard | LightGBM |
|---|---:|---:|
| Gini [95% CI] | 0.297 [0.292, 0.302] | **0.347 [0.342, 0.352]** |
| KS | 0.212 | 0.250 |
| Brier | 0.1227 | 0.1209 |
| Mean PD (actual 14.89%) | 13.17% | 13.45% |
| Mean abs calibration gap by decile | 1.75 pp | 1.50 pp |
| Dev (in-sample) Gini | 0.293 | 0.415 |

- **Δ Gini = +0.050 [+0.047, +0.053]**, challenger better in all 1,000 resamples. Calibration is no worse. The
  pre-set rule ("replace only if the CI excludes zero and calibration is no worse") is met.
- **Decomposition of the lift:** model form on the same 9 variables +0.011 [+0.009, +0.013]; the 11 variables
  dropped by the IV filter +0.039 [+0.036, +0.042]; `addr_state` alone +0.002 [+0.0005, +0.004].
- **Loan-to-income.** Loan amount alone is useless (IV 0.0006) and non-monotonic: the largest loans default least
  (11.6% vs 13.7%), because high earners take them. Relative to income it is a clean driver: bad rate 10.8% →
  17.5% from the lowest to the highest loan-to-income quintile. LightGBM finds this interaction; the univariate IV
  filter cannot.

**Interpretation and trade-off.**
- Most of the gain (about 4/5) is information, not the algorithm. A scorecard with an engineered
  `loan_to_income` feature (and IV screening done after such ratios are built) would recover much of it while
  keeping reason codes. This is the cheaper, more governable path.
- The challenger overfits more (0.415 in-sample vs 0.347 OOT) but still generalises better than the scorecard.
- Gain importance overstates `addr_state` (18% of gain, only 0.002 Gini). Geography is also a fair-lending
  (redlining) proxy, so a lender would exclude it regardless of lift.
- Both models under-predict 2015 by about 1.5 pp on average. The challenger does not solve drift; the
  recalibration recommendation stands for whichever model is used.

**Interview Q — scorecard or gradient boosting?**
- Decide with a pre-agreed rule, not by eye: paired bootstrap of the Gini difference on an out-of-time sample,
  plus a calibration check. Paired matters: both models are scored on the same resample, so the sampling noise
  common to both cancels and the CI of the *difference* is much narrower than the two separate CIs suggest.
- A Gini gain is not money yet. Translate it: what does the challenger earn at the chosen cut-off (Stage 7)?
- Ask where the gain comes from. Here an ablation shows it is mostly features, so the explainable model can be
  improved instead of replaced. If the gain had been pure model form, the case for the black box (with SHAP
  reason codes, monotone constraints and a heavier validation) would be stronger.

## Stage 6 — Stability (PSI), both models

**What was built.** `src/stability.py`, `sql/06_bin_counts.sql`, `sql/06b_level_by_quarter.sql`.
1. Both models on one points scale (LightGBM PD → score with the same 600 / 50:1 / PDO 20 scaling) and binned by
   **their own dev score deciles** (10 bins, cut on 2012–14).
2. PSI = Σ (actual share − expected share) · ln(actual / expected), shares floored at 0.0001. Expected = all of
   2012–14. Thresholds: < 0.10 stable, 0.10–0.25 monitor, ≥ 0.25 significant shift.
3. Score PSI dev → 2015, per dev year, and per issue quarter (a monitoring view), next to actual bad rate vs
   each model's mean predicted PD by quarter.
4. Feature PSI for all 20 candidates on the scorecard's dev-fitted optimal bins, with and without the Missing bin.
5. Characteristic analysis for the scorecard: Σ (OOT share − dev share) × bin points per variable = how many
   points that variable's drift moved the average score. The sum matches the actual mean score shift exactly.
6. `tests/test_stability.py`: identical → 0; hand-computed 0.228218 for (¼,¼,¼,¼) → (0.1, 0.2, 0.3, 0.4); empty
   bin floored (finite, known value); symmetry; thresholds.

**Key numbers.**

| | Scorecard | LightGBM |
|---|---:|---:|
| Score PSI 2012–14 → 2015 | **0.0010** | **0.0016** |
| Max quarterly PSI in 2015 | 0.004 | 0.005 |
| 2015 actual bad rate vs mean predicted PD | 14.89% vs 13.17% | 14.89% vs 13.45% |

- **Both scores are perfectly stable, while the bad rate rose 1.6 pp.** The two panels of
  `06_psi_and_level_by_quarter.png` show it: PSI stays near zero through 2015, and the black actual line pulls away
  from both predicted-PD lines from 2014Q4. PSI measures *who applies* (population drift); the 2015 problem is
  *how the same people behave* (concept drift, Stage 1 decomposition). PSI is blind to it by construction.
- **Feature PSI:** all stable except `mort_acc` 0.111 ("monitor"). It is an artefact: `mort_acc` was not
  recorded for 92% of 2012Q1 loans, so the dev Missing bin (2.0%) is empty in 2015 and the floored log term blows
  up. Without the Missing bin its PSI is 0.007. The same artefact gives the scorecard a 0.095 PSI in 2012Q1.
- Real but small shifts: `verification_status` 0.070 (Source Verified 30% → 42%), `dti` 0.041 (mean 17.2 → 18.5),
  `inq_last_6mths` 0.041 (mean 0.77 → 0.58; zero inquiries 53% → 61%).
- **Characteristic analysis:** the mean scorecard score moved only **+0.34 points**. Fewer inquiries add +0.93,
  higher DTI takes −0.73, FICO −0.28, income +0.24, the rest less. Offsetting drifts, and on paper the 2015
  applicant looks slightly *safer*, while 2015 loans default more. Same story as the grade-mix decomposition.
- Concept drift is visible inside segments too: Verified borrowers defaulted 14.4% in dev vs 18.9% in 2015.

**What a monitoring pack should contain (the lesson).** PSI on score and features (population), *plus* early
performance tracking: vintage default at MOB 6/12 vs the model's expected PD for that vintage (Stage 2 shows
~30% of lifetime defaults by MOB 12), and an actual-vs-expected ratio by score band. Only the second catches 2015.

**Interview Q3 (part 2) — what is PSI and what does it miss?**
- PSI compares two distributions of one variable over fixed bins: Σ (a − e)·ln(a / e). It is a symmetric
  version of KL divergence (KL(a‖e) + KL(e‖a)). Rule of thumb: < 0.1 stable, 0.1–0.25 investigate, > 0.25
  significant shift, usually a rebuild trigger.
- Pitfalls: depends on the binning (use dev deciles of the score; keep bins fixed); empty bins need a floor, and
  a structurally empty bin (a field not collected in one period) inflates PSI, as `mort_acc` shows; large samples
  make tiny shifts "significant" in a statistical test but PSI is a magnitude, not a test.
- **It misses concept drift**: if the mix of applicants is unchanged but the same score now means a higher
  default rate, PSI stays at zero. That is exactly 2015 here: score PSI 0.001 with bad rate +1.6 pp. You catch
  it with performance monitoring (actual vs expected bad rate by score band, early vintage reads), not with PSI.

## Stage 7 — ENPV and the cut-off, both models

**What was built.** `src/npv.py`, `sql/07_npv_input.sql`, `sql/07b_npv_assumptions.sql`, `tests/test_npv.py`.
1. ENPV per 2015 loan for each model's PD: A = funded amount, M = instalment, δ = 8%/12, c = $150,
   m = mean months on book at default in the loan's dev score decile (17–20), B_m from the amortisation formula
   at the loan's own rate, LGD = max(dev mean 0.889, floor 0.6) = 0.889, recoveries 5 months after default.
2. Approval table: loans sorted by score (best first), approval 0%, 5% … 100%: number approved, actual bad rate,
   total ENPV, total realised profit (payments − funded − c, undiscounted).
3. Two additions, because undiscounted profit is not comparable with a discounted ENPV:
   - **Realised NPV (approx.)**: actual payments spread evenly up to the last payment month, net recoveries 5
     months later, discounted at the same 8%.
   - **Annual return (IRR) of each 5% score band**, expected (rate where the band's ENPV = 0) and realised. A band
     is worth approving when its return is above the cost of funds, so this one chart gives the cut-off for *any*
     cost of funds.
4. Best cut-off for costs of funds from 3% to 10%; sensitivity (±20% on discount rate, LGD, acquisition cost,
   plus PD level as an extra); LightGBM vs scorecard in money at equal approval rates (paired bootstrap).
5. Tests: PD = 0 returns PV_good exactly; no discounting gives 36·M − A − c; annuity factor = explicit sum;
   balance A at m = 0 and 0 at m = 36; default before any payment with LGD = 1 loses A + c.

**Key numbers (OOT 2015, $3.62bn funded, 283,026 loans).**

| | Scorecard | LightGBM |
|---|---:|---:|
| Total ENPV, approve all | −$62.4M | −$79.9M |
| Best approval rate at 8% | **0% (approve nobody)** | **0%** |
| Best non-zero rate (5%): ENPV, bad rate | −$8.6M, 3.1% | −$8.9M, 2.7% |
| Expected annual return of the whole book | 6.8% | 6.5% |
| Realised annual return, whole book (approx.) | 4.4% | 4.4% |
| Realised profit, approve all (undiscounted) | +$195.0M | +$195.0M |
| Realised NPV at 8%, approve all (approx.) | −$145.2M | −$145.2M |

- **No band clears an 8% cost of funds.** The expected return of every 5% score band is 4.3–7.4%. It is hump-shaped:
  the safest band is priced at 6.9% and earns 5.6%; the middle bands earn ~7.4%; the riskiest earns 4.9%. So ENPV
  is negative at every approval rate, and the max-ENPV rule says approve nobody. The realised outcome agrees: the
  2015 book returned about 4.4% a year, −$145M of NPV at 8%, though it made +$195M before discounting.
- **Best cut-off by cost of funds** (expected, scorecard): ≤ 4.5% → approve 100%; 5–5.5% → 95%; 6–6.5% → 90%;
  ≥ 7% → 0%. The cut-off is a cliff, because the expected-return curve is flat at 7–7.4% over most bands.
  On realised returns the answer is stricter: 3% → 80%, 4% → 60%, 5% → 40%, ≥ 6% → 0%. The realised curve
  falls steadily from 5.5% (best band) to 0.2% (worst band); with the 2015 drift the model over-states the
  return of the risky half of the book by 2–5 pp.
- **Expected vs realised gap (6.8% vs 4.4%).** Mostly the 2015 concept drift: actual defaults exceeded the
  dev-calibrated PD by 1.7 pp, concentrated in the riskier bands. Prepayment (goods last 26.6 months, not 36) and
  the approximate cash-flow timing also contribute. Same message as Stages 4 and 6: the level is wrong, the ranking is fine.
- **Sensitivity (±20%, whole-book ENPV):** discount rate −$81M / +$84M (and −20%, i.e. 6.4%, moves the best cut-off to
  approve 90%); PD level ∓$38M; LGD −$22M / +$35M (+20% capped at 100%); acquisition cost ∓$8M. Only the discount
  rate moves the cut-off.
- **LightGBM vs scorecard, same approval rate** (realised, 2015):

  | Approval | Bad rate SC / LGBM | Realised return SC / LGBM | Realised NPV Δ [95% CI] | Realised profit Δ [95% CI] |
  |---|---|---|---|---|
  | 50% | 9.5% / 8.6% | 5.25% / 5.53% | +$11.7M [+10.2, +13.2] | −$5.7M [−7.5, −4.1] |
  | 70% | 11.5% / 10.8% | 4.97% / 5.22% | +$13.3M [+11.9, +14.8] | −$3.6M [−5.2, −1.9] |
  | 90% | 13.5% / 13.2% | 4.62% / 4.79% | +$10.2M [+9.0, +11.3] | +$0.7M [−0.6, +1.9] |

  LightGBM's book defaults less and earns +0.2–0.3 pp a year more. It also lends 3–9% fewer dollars (it learned that
  large loans relative to income are risky), so undiscounted profit (a volume measure) is lower, while NPV at 8%
  (where every dollar lost money) is higher. Return on funds, which does not depend on volume, favours LightGBM.

**Interpretation.** The max-ENPV cut-off is degenerate at 8%: in 2015 Lending Club priced
its loans below an 8% cost of capital, and the realised data confirm it. The useful outputs are the return-by-band
curve (which gives the cut-off for any funding cost) and the statement that the cut-off depends far more on the cost
of funds than on LGD or acquisition cost.

**Interview Q5 — walk through the ENPV formula; which assumption moves the cut-off most?**
- ENPV = (1 − PD)·PV_good + PD·PV_bad. **PD** is the weight between the two scenarios. **EAD** enters as B_m, the
  balance still owed when the borrower stops paying after m months. **LGD** decides how much of B_m comes back,
  5 months later. PV_good is the present value of all 36 instalments; both scenarios subtract the amount lent and
  the acquisition cost.
- A loan is worth approving when ENPV > 0, i.e. PD < PV_good / (PV_good − PV_bad): the break-even PD. With thin
  margins, PV_good is small, so the break-even PD is low and very sensitive to anything that changes PV_good.
- **The discount rate (cost of funds) moves it most.** These loans' expected return is ~7%; at 8% every band loses,
  at 6.4% the best cut-off jumps to approving 90%. PD level is second (2015 PDs were 13% too low), LGD third
  (already near 90%, little room), acquisition cost last ($150 on a $13k loan).

---

## Stage 8 — Adverse selection (price vs risk), both models

**What was built.** `src/adverse_selection.py`, `sql/08_adverse_input.sql`, `sql/08b_bad_rate_by_decile_tercile.sql`,
`tests/test_adverse_selection.py`. Lending Club's own price (`int_rate`, `sub_grade`) is used here for the first time:
it never entered either model.
1. Inside each score decile (dev deciles), loans are split into thirds by `int_rate`, and the bad rates of the thirds
   are compared. Because the thirds are formed inside the decile, they compare borrowers with almost the same score.
2. Logistic regression `bad ~ score + int_rate` on 2012–14. The `int_rate` coefficient is reported with a 95% Wald
   interval, as an odds ratio per +1 pp of annual rate, and as an average marginal effect (pp of bad rate).
3. Robustness: score deciles as dummies (in case the score is not linear in log-odds), issue-year effects, and
   sub-grade + issue-quarter effects. The last one keeps only the price changes Lending Club made to the *same*
   sub-grade over time (residual rate SD ≈ 0.5 pp, against 3.9 pp overall). 2015 re-estimates the main
   specification as a check; nothing is chosen on it.

**Key numbers (dev 2012–14, 306,462 loans).**

| | Scorecard | LightGBM |
|---|---:|---:|
| Correlation of score with int_rate | −0.61 | −0.61 |
| Dearest vs cheapest third inside a decile: rate gap / bad-rate gap | 6.6 pp / **+6.4 pp** | 6.7 pp / **+3.0 pp** |
| Deciles where the dearest third defaults more | 10 of 10 | 10 of 10 |
| Odds ratio per +1 pp of rate, `bad ~ score + rate` [95% CI] | **1.082 [1.078, 1.085]** | **1.032 [1.029, 1.036]** |
| Same as a marginal effect: +1 pp of rate → bad rate | +0.87 pp [0.83, 0.90] | +0.34 pp [0.30, 0.37] |
| With score-decile dummies / with year effects | 1.083 / 1.086 | 1.038 / 1.035 |
| Within sub-grade and quarter (Lending Club's own repricing only) | 0.991 [0.964, 1.019] | 0.975 [0.948, 1.003] |
| Re-estimated on 2015 | 1.136 [1.132, 1.139] | 1.112 [1.109, 1.116] |
| Rate alone, no score | 1.136 | 1.136 |

- **At equal score, dearer loans default more.** In every decile, for both models. With the scorecard the dearest
  third defaults 6.4 pp more than the cheapest third of the same decile; each +1 pp of rate adds ~0.9 pp of bad rate.
- **The better model leaves less for price to explain.** LightGBM's coefficient is 60% smaller (1.032 vs 1.082). Part
  of the "price effect" is simply information Lending Club's grade has and the scorecard lacks (loan size relative to
  income, state, employment…). LightGBM uses more of it, so less is left in the price.
- **When Lending Club changed the price of the same sub-grade, defaults did not follow.** With sub-grade and quarter
  effects the coefficient is ~0 and the interval excludes the main estimate (upper bound 1.019 < 1.078). These price
  changes are small (SD 0.5 pp), and Lending Club may have changed its grade boundaries at the same time, so this is
  a hint, not proof. But it says the pricing itself does not cause much default within that range.
- **In 2015 the price knew more than our models.** The coefficient re-estimated on 2015 is much larger (scorecard
  1.136, LightGBM 1.112, almost the "rate alone" value) and the in-decile gap widens to 10.8 / 9.2 pp. Lending Club's
  2015 grades captured part of the drift (Stages 4 and 6) that our 2012–14 models missed. Practical consequence: the
  price is a useful monitoring signal. If loans priced high for their score start to default more, the score is going stale.

**Interview Q6 — adverse selection vs moral hazard: what does the price coefficient show and what can't it show?**
- **What it shows:** at the same score, borrowers who pay a higher rate default more (OR 1.08 per pp for the
  scorecard, 1.03 for LightGBM, intervals far from 1). Price carries risk information our score does not.
- **Three stories fit that fact:**
  1. *Adverse selection* — who takes the loan: riskier people are more willing to accept expensive credit, so a
     high price attracts a riskier pool.
  2. *Moral hazard* — what the loan does: a higher rate means a higher payment, and the payment itself pushes some
     borrowers into default.
  3. *Better information* — Lending Club priced on information we do not have, so "expensive at the same score" just
     means "riskier in ways our score does not see". The drop from 1.08 to 1.03 when the score improves shows this
     story explains a large part.
- **What it can't show:** which story is true. Observational data cannot separate them, because the price was chosen
  *because* of the risk. Within-sub-grade repricing (no effect within ±0.5 pp) argues against strong moral hazard,
  but it is not randomised either.
- **What could separate them:** a pricing A/B test. Randomly offer the same applicants different rates. A difference
  in who *accepts* measures adverse selection; a difference in default among those who accept, at a randomly
  assigned rate, measures moral hazard.
- **Why it matters for the cut-off:** an NPV model that treats PD as independent of price will overvalue a price rise.
  A higher rate raises PV_good but may also raise PD, through selection or through the payment.

**Interview Q7 — three ways this analysis could mislead a real credit team.**
1. **Approximate default timing and cash flows.** Lending Club data have no monthly payment history. Months on book
   at default are inferred from the last payment date; realised NPV spreads payments evenly to that date. Loss
   timing, EAD (balance at default) and therefore NPV are approximate. Prepayment (goods last 26.6 months, not 36)
   is not modelled in ENPV.
2. **No reject inference.** We only see loans Lending Club approved. The models never saw anyone it declined, so the
   PDs and the cut-off apply to *its* approved population. Pushing approval beyond its policy, or applying the score
   to a different application stream, would meet borrowers riskier than anything in the data.
3. **US 2012–2015 conditions.** A benign, low-rate economy with falling unemployment, and a lender growing fast. Even
   inside this window risk rose in 2015 (concept drift: same score, more defaults) while PSI stayed near zero. A
   recession, a new marketing channel or a policy change would break the calibration faster, and none of this tests
   a downturn. Plus: an 8% cost of funds is our own assumption, and the cut-off depends on it more than on anything else.
