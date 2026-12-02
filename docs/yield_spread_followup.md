# Yield-spread follow-up

## 1. The spread is already a number, not a 1/0 flag

Our models use **spread = 10-year yield (GS10) − 3-month yield (TB3MS)**, in
percentage points. The code never turns it into a 1/0 "inverted or not" flag.

The difference matters. A flag treats −0.01 and −2.45 the same. The actual number
tells the model *how* inverted the curve is.

| Predictor month t | GS10 | TB3MS | Spread | Probability of recession status in t+6 | Recession happened? |
|---|---:|---:|---:|---:|---|
| Oct 1973 | 6.79 | 7.22 | −0.43 | 39.4% | Yes |
| Dec 2006 | 4.56 | 4.85 | −0.29 | 38.9% | No |
| Jan 2023 | 3.53 | 4.54 | −1.01 | 47.2% | No |

A flag would score all three months as "1." The model gives each a different
probability. Exact values are in [`worked_examples.json`](figures/yield_spread/worked_examples.json).
The dates above are predictor months. For October 1973, assumed issuance is
November 15, 1973 and the target is April 1974; all three examples record their
issuance and target dates in that JSON.

**Where to check in the code:**
- `economic.py` computes the spread.
- `baseline.py` (Model A) and `music_model.py` (Model B) use it as a number.
- Existing tests in `tests/test_economic.py` and `tests/test_baseline.py` confirm this.

## 2. How to read the probabilities

The baseline model is `P(recession in month t+6) = Φ(β0 + β1 × spread_t)`.

- **What actually happens** is yes or no: is month t+6 a recession month?
- **The model's output** is a probability from 0% to 100%. We score the probabilities
  directly, without cutting them off at 50%.
- **The model is refit for every predictor month t** using training rows whose
  target months are at or before t−1. This is an assumed eligibility boundary,
  not reconstructed historical data availability. Coefficients change over time;
  there is no single fixed curve.
- **Assumed issuance is the 15th of t+1**; the single-month target remains t+6
  relative to the predictor month, not six months after issuance.
- **Forecasts cover** every month from Oct 1973 to Mar 2026 (630 forecasts). Earlier
  records are training candidates subject to the target boundary. Predictor months
  from Apr 2026 onward are outside the bundled evaluation snapshot's target coverage.
- **It's retrospective:** it uses the bundled final-vintage values and retrospective
  recession labels, not a reconstruction of what was known at each issuance date.

**Spread vs. probability.** More inverted spreads give higher probabilities. The
gray lines show the model at four points in time; the curve moves as it is refit.

![Spread vs probability](figures/yield_spread/spread_vs_probability.png)

**Coefficients over time.** Each monthly refit gives slightly different numbers.

![Refit coefficients](figures/yield_spread/refit_coefficients.png)

**Probability over time.** The probability rises before most recessions (gray), but
often peaks only around 40%. It gave a false alarm in 2023–24 and missed COVID.

![Probability timeline](figures/yield_spread/probability_timeline.png)

## 3. Extra test: does the *change* in spread help?

> **Supplementary:** a separate test, not part of the original experiment.

We added one feature, **Δspread = this month's spread − last month's spread**. It is
only computed when last month's data actually exists. We compared:

- **Spread only** (the normal model)
- **Spread + Δspread**

Both models were refit every month on the **same 629 months** (Nov 1973 – Mar 2026),
using the same rules. That sample has 69 recession months across 7 recessions. We did
no tuning.

| Metric | Spread only | Spread + Δspread |
|---|---:|---:|
| Brier score (lower = better) | 0.0944 | 0.0924 |
| ROC-AUC (higher = better) | 0.717 | 0.742 |
| Average precision (higher = better) | 0.304 | 0.340 |
| Log loss (lower = better) | 0.337 | 0.333 |

**What it means:**
- Adding Δspread was **slightly better on every metric**, with about a 2% lower Brier score.
- A rising spread raised the predicted risk conditional on the spread level. Rate
  cuts during recessions are one possible economic interpretation; this comparison
  does not test a causal policy mechanism.
- **The improvement is not statistically clear.** The 95% ranges for the Brier
  difference include zero (about −0.007 to +0.003), and the p-values are about 0.4.
  With only 7 recessions, we can't tell it apart from noise.

**Where the gain comes from.** Splitting each month's Brier difference (Δspread model
minus spread only) by whether the economy was in recession at predictor month t and
at the target month t+6:

| Economy at t → at t+6 | Months | Mean difference | Share of net gain |
|---|---:|---:|---:|
| Expansion → expansion | 522 | −0.0001 | 5% |
| Expansion → recession (early warning) | 33 | −0.0213 | 56% |
| Recession → recession | 36 | −0.0471 | 135% |
| Recession → expansion (recovery) | 38 | +0.0318 | −96% |

Negative means Δspread did better. Shares add to 100%; they can exceed it or go below
zero because recovery months give back gains made elsewhere. The largest **gross**
improvement is in continuing recessions (135.385% of net gain), but recovery losses
contribute −96.486%. Together, months already in recession at t account for **38.899%
of net gain**. Expansion-to-recession months account for **56.108%**, and ordinary
expansion months the remaining 4.993%. This retrospective decomposition does not
establish that Δspread is primarily a coincident or leading signal. To reproduce, join
the `ok` rows of `predictions.csv` to `USREC_t` in `data/processed/economic_monthly.csv`
by `predictor_month`.

**Conclusion:** Δspread has a small observed improvement, but all reported block
intervals include zero. Continuing recessions supply the largest gross benefit;
after recovery losses, expansion-to-recession months supply more net benefit than
months already in recession. Neither robust improvement nor a leading/coincident
classification is established. We kept the original model unchanged.

## Files and how to rerun

| What | Where |
|---|---|
| Results | [`results/supplementary_spread_change/`](results/supplementary_spread_change/) (`metrics.json` has every number) |
| Model code | `src/music_recession/spread_change.py` |
| Rerun the comparison | `python scripts/run_spread_change_comparison.py --out <new folder>` |
| Redraw the figures | `python scripts/make_spread_probability_figure.py --out <new folder>` |
| Tests | `tests/test_spread_change.py` |

## Review corrections — December 2, 2026

The explanations and figure labels were corrected without changing models or
saved results. The numerical code and tests are byte-identical to reviewed head
`a035fae6ad0dacdade5dd0c046f8f0361e201cef`, whose full offline suite passed 228
tests with no failures or skips. The affected worked-example test passed again
(1 passed in 0.80 seconds); all 11 supplementary manifest hashes still match.
All three figures were regenerated and visually checked, and their worked-example
JSON is unchanged. The gross/net decomposition above was rechecked from the saved
predictions joined to final `USREC_t`; this does not establish real-time label
availability or a causal leading/coincident classification.
