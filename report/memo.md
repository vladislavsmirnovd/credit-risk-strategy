# Memo: approval cut-off for 36-month consumer loans

**To:** Risk committee · **Data:** Lending Club 36-month loans 2012–2015 (589,488 loans), UCI credit-card
payments 2005 · **Models fitted on 2012–14, every figure below tested on 2015 loans (out of time)**

## 1. Decision

**At an 8% cost of funds, do not lend into this book: no approval cut-off earns a positive NPV.** For every
approval rate from 5% to 100%, the 2015 loans' expected NPV is negative: −$80M for the whole book with the
LightGBM model, −$62M with the scorecard. The best non-zero option, approving the top 5%, still loses $9M. The
actual payments confirm this. The 2015 book returned **4.4% a year** after losses. That is +$195M in plain dollars
but **−$145M** in NPV at 8%.

**The cut-off depends on the cost of funds, so it is set from this table.** No band of loans earns more than
7.4% a year even on the model's estimate, so the threshold is a cliff, not a slope.

| Cost of funds | Model's best approval rate (LightGBM) | Best approval rate on actual 2015 payments | Bad rate at that rate | Realised NPV |
|---|---|---|---|---|
| 4% | 100% | 65% | 10.3% | +$37M |
| **5%** | 95% | **40%** | **7.4%** | **+$12M** |
| 5.5% | 90% | 35% | 6.9% | +$3M |
| ≥ 6% | 85–90% (≥ 7%: 0%) | 0% | — | — |

**Recommendation.** If funds cost 5%, approve the best 40% of applicants by the LightGBM score. That gives a bad
rate of 7.4% (against 14.9% for the whole book), realised NPV of +$12M and expected NPV of +$33M at that cut-off.
The model alone would approve 95%. It over-states returns in the riskier half of the book, because 2015 risk rose
after it was fitted. **Use LightGBM, not the scorecard:** at the same approval rate it earns 0.2–0.3 pp a year more
(70% approval: 5.22% vs 4.97%), with +$10M to +$13M of realised NPV (95% interval excludes zero).

## 2. Model quality

| | Scorecard (9 variables, WoE logit) | LightGBM (20 variables) |
|---|---:|---:|
| Gini, 2015 [95% bootstrap interval] | 0.297 [0.292, 0.302] | **0.347 [0.342, 0.352]** |
| KS / Brier, 2015 | 0.212 / 0.123 | 0.250 / 0.121 |
| Mean predicted vs actual bad rate, 2015 | 13.2% vs 14.9% | 13.5% vs 14.9% |
| Score PSI 2012–14 → 2015 | 0.0010 | 0.0016 |

- LightGBM's lead is +0.050 Gini [+0.047, +0.053]. About four-fifths of it comes from the 11 variables the scorecard did
  not use (loan amount, revolving balance, employment, state…), one-fifth from the model's form.
- **The ranking is stable, but the level is not.** Score PSI is near zero, and no feature is above 0.10 once an
  artefact (`mort_acc` missing in 2012) is removed. Yet 2015 loans defaulted 1.7 pp more than predicted. Applicants
  looked the same and behaved worse. PSI cannot see this kind of drift.
- A price check shows the same thing. At equal score, each +1 pp of interest rate raises the odds of default by
  ×1.032 [1.029, 1.036] for LightGBM and ×1.082 for the scorecard. On 2015 data this rises to ×1.11. Lending Club's
  pricing captured part of the 2015 risk our models missed. When Lending Club repriced the same sub-grade, defaults
  did not move (×0.98, interval includes 1). So the price effect is mostly information, not price causing default.
  Telling adverse selection from moral hazard would need a randomised pricing test.

## 3. Vintages and roll rates

- **Vintages.** 2015 vintages are the worst in the sample: 15.4% cumulative default at month 36 for 2015Q2,
  against 11.9% for 2013Q4. Their grade mix implied 12.5–13.1%. The gap is visible by month 12, which is when
  about 30% of lifetime defaults have happened (75% by month 24). The rise is within grades (+2.0 pp), not from mix
  (−0.4 pp).
- **Roll rates (credit cards, separate portfolio).** A Markov roll-rate matrix forecasts 90+ days past due in
  September at 2.7%, against 3.1% actual. A naive "nothing changes" forecast misses by 1.8 pp. The 6-month expected
  loss is **4.7% of balances**, with 3.1% as a lower bound if the unreliable 30-day bucket is kept separate. The
  data change how they code one-month arrears in September, which is why we merged the 30- and 60-day buckets.

## 4. Key assumptions (all in `config.yaml`)

| Assumption | Value | Effect of ±20% on whole-book ENPV |
|---|---|---|
| Cost of funds (discount rate) | 8% a year | −$80M / +$84M; at 6.4% the best cut-off becomes 85–90% |
| PD level | model PD, calibrated on 2012–14 | ∓$38–41M |
| LGD | 0.889 (2012–14 average; floor 0.6) | −$22M / +$35M |
| Acquisition cost | $150 per loan | ∓$8M |
| Months to default / recovery delay | 17–20 by score decile / 5 months | — |

Cash flows are approximate: there is no monthly payment history, so default timing is inferred from the last
payment date. Prepayment is not in the expected NPV.

## 5. Three risks and how to monitor them

1. **Calibration drift (already happening).** In 2015 risk rose at the same score, and PSI stayed flat. *Monitor
   monthly:* predicted vs actual early delinquency (30+ days at month 6 and month 12) by score decile and vintage.
   Also track the bad rate of loans priced high for their score. Recalibrate when the vintage gap exceeds 1 pp.
2. **Thin margin over funding cost.** The best band returns ~7% expected and ~5.5% realised, so a 1 pp change in
   funding cost or pricing moves the cut-off from "approve most" to "approve none". *Monitor:* funding cost
   against the return-by-score-band curve. Rerun the cut-off table whenever either changes.
3. **Population and policy change.** The models only saw loans Lending Club approved (no reject inference).
   Approving beyond its old policy, or a new marketing channel, brings applicants unlike any in the data. *Monitor:*
   score and feature PSI monthly (alert at 0.10, act at 0.25), verification mix and application volume. Keep a small
   random approval sample below the cut-off to learn about the declined.
