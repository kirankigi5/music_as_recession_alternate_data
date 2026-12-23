# Can Popular Music Predict U.S. Recessions?

**Detailed project report · NYU Predictive Analytics · Fall 2026 · Team 5**<br />
Keefer Wu · Nathan Starkman · Kiran Reddy Bhumireddy<br />
December 18, 2026

## 1. Question and answer

We asked whether the emotions in popular song lyrics, weighted by how popular each song was, improve recession forecasts beyond the Treasury yield curve. The test is a paired comparison. Model A is a Probit on the spread between 10 year and 3 month Treasury yields. Model B is the same Probit with six monthly lyric emotions added. Each month both models are refit on the same rows and forecast whether the month six months ahead will be a recession month, so any gap between them comes from the music.

In our test the answer is no. On 183 paired monthly forecasts made from November 1993 to December 2023, adding the lyrics raised the Brier score (mean squared probability error, lower is better) from 0.090 to 0.120, about 33% more error. ROC-AUC fell from 0.646 to 0.431, below the 0.5 of a random ranking. Whether that gap is distinguishable from chance depends on how correlated months are handled. The interval from 6 month calendar blocks excludes zero, and the 12 and 24 month intervals include it. We read the evidence as no observed benefit from the music.

This is a qualified negative result. Only three recessions fall in the test window and nobody checked the emotion scores by hand, so the project does not show that music carries no economic information. Section 7 discusses possible reasons the test came out this way. They apply to most attempts to forecast rare events from alternative data.

Harvey (1986) linked the slope of the yield curve to future growth, and Estrella and Mishkin (1998) used the spread in a recession Probit. Model A follows them. Zullow (1991) found that pessimism in song lyrics and newsmagazines preceded drops in consumer optimism and spending. De Lucio and Palomeque (2023) studied how music preferences shift over the business cycle, and Foramitti et al. (2025) documented rising stress and negativity in Billboard lyrics from 1973 to 2023. Our lyrics corpus comes from their study. Demszky et al. (2020) created the GoEmotions labels we use. None of these papers tests whether lyric emotion adds forecasting value once the yield curve is already in the model, which is the question here.

## 2. Data and features

| Source | Use |
|---|---|
| FRED GS10, TB3MS and USREC | Treasury yields and the NBER recession indicator, 876 months from April 1953 to March 2026 |
| Billboard Hot 100 | Every weekly chart from 1973 to 2023, covering 21,542 distinct songs |
| OSF historical lyrics corpus | Lyrics matched to chart songs by title and artist |
| RoBERTa GoEmotions classifier | Pretrained emotion model, used frozen (`SamLowe/roberta-base-go_emotions`, revision `d7504834`) |

Songs mostly survived the pipeline. Of 19,096 lyric candidates, 18,689 were consistently English and 16,290 passed every automated screen. Those 16,290 songs carry 78% of all chart weight. Each was scored in chunks of at most 480 tokens, and we kept 6 of the model's 27 emotions, chosen before any forecasting: joy, sadness, fear, anger, nervousness and optimism.

Each weekly chart appearance gets weight 101 minus its rank, so a number one song counts 100 and the song at 100 counts 1. A month's feature is the weighted mean of each emotion over the songs we could score, and its coverage is the share of the month's chart weight those songs represent. A song without usable lyrics lowers coverage and is never scored as zero emotion, since a zero would claim the song expresses nothing.

Months were the bottleneck. Median coverage was 92% in the 1980s and fell to 71% in the 2000s, 66% in the 2010s and 61% in 2020–23. Much of that decline traces to one flag. For 2,309 of the 2,806 flagged songs (11.6% of chart weight), the lyrics lookup had queried a shortened artist credit, usually by dropping a featured artist, so the matched recording needs review before it can be used. For most of those songs this was the only flag. Featured artists became common after 2000. If the flagged songs passed review and were admitted, median coverage in the 2000s and 2010s could rise to about 92%, but that gain is hypothetical until the review is done.

We set the coverage threshold before seeing any forecast score, using a script that never reads model predictions. A stricter rule gives cleaner months but leaves too few of them, because each forecast needs at least 240 eligible training months. At 85% or higher no forecast is possible at all. We used 70% for the primary sample and 75% and 80% as sensitivity checks.

| Minimum coverage | Months passing coverage | Months eligible | Paired forecasts |
|---|---:|---:|---:|
| 70% primary | 433 | 429 | 183 |
| 75% sensitivity | 352 | 348 | 102 |
| 80% sensitivity | 295 | 291 | 45 |

Four months from December 1976 to March 1977 have missing chart slots and are dropped. Even at 70% the test window reaches only three recessions, 2001, 2008–09 and 2020, which contribute 8, 5 and 2 recession months. The pitch planned to start in 1959, but the lyrics corpus starts in 1973 and the first 240 eligible months go to training, so no threshold choice can add episodes. See the [course data policy](../exploratory_course_policy.md) and [source review](../osf_source_use_review.md) for the matching rules.

## 3. Models and forecast calendar

**Model A:** `P(recession in t+6) = Φ(β0 + β1 × spread_t)`<br />
**Model B:** `P(recession in t+6) = Φ(β0 + β1 × spread_t + γ′E_t)`

Φ is the standard normal CDF, spread_t is GS10 minus TB3MS in percentage points, and E_t holds the six emotion means for month t. The spread enters as a number, so a curve inverted by 2 points counts for more than one inverted by 0.1. Model A has 2 parameters and Model B has 8. Both are plain maximum likelihood fits with no regularization, and Model B standardizes the emotions using training rows only.

The calendar was fixed before any music work. Month t is when the spread and emotions are observed. We assume the forecast is issued on the 15th of month t+1 and score it against the NBER recession indicator in month t+6, six months from t. The target is whether that single month is a recession month, which is a different question from whether a recession starts at some point in the next six months. At each step both models are refit from scratch on one shared list of training rows whose targets fall at or before t−1, and at least 240 such rows are required. The first primary forecast, for example, uses November 1993 data, is issued December 15, 1993, is scored against May 1994, and trains on targets through October 1993. The full rules are in the [forecast protocol](../forecast_protocol.md).

This is a pseudo out of sample test. It uses final revised FRED values, NBER dates announced well after the fact and an emotion model trained in the 2020s, so it is not what a forecaster could have done in real time.

| CRISP-DM phase | What we did |
|---|---|
| Business understanding | Asked whether lyric emotion adds value beyond the yield curve, with recession status at t+6 as the target and Brier as the score |
| Data understanding | Audited the FRED, Billboard and OSF sources and measured coverage by decade |
| Data preparation | Matched titles and artists, screened lyrics, chunked long texts, weighted by rank and joined by month |
| Modeling | Paired expanding window Probit, Model A against Model B |
| Evaluation | Brier, ROC-AUC, average precision and calendar block uncertainty on identical dates |
| Deployment | Reproducible research code with saved predictions, and no claim of real time forecasting |

Some standard steps were left out on purpose. PCA would have replaced the six emotions that the question is about. A random train/test split would have leaked future months into training. We added no models after seeing results, since that amounts to searching for a better number, and missing lyrics were never filled with zeros.

## 4. Results

Before any music work we backtested Model A alone on every month from October 1973 to March 2026. It produced 630 forecasts with a Brier score of 0.0949 and a ROC-AUC of 0.720. That run covers a longer and different set of months than the paired test, so its numbers cannot be compared with Model B.

![Brier scores for four forecasts on the same 183 primary dates](figures/primary_benchmarks.png)

Model B was worse than Model A on the primary sample, with a Brier score of 0.1202 against 0.0904, a difference of +0.030. The pitch defined improvement as 100 × (BS_A − BS_B) / BS_A, which comes to −33%. B also had lower ROC-AUC (0.431 against 0.646) and lower average precision (0.072 against 0.169). The 75% and 80% samples point the same way (Appendix A), but their dates are subsets of the primary dates, so they do not count as independent confirmation.

Two reference forecasts added after peer review put this in context. Predicting each month's training recession rate, with no predictors at all, scores 0.0830 on the same 183 dates. Model A trained on the full history back to 1953 scores 0.0848. Both beat paired Model A, whose training starts in 1973. On this window the paired yield curve model does worse than simply forecasting the base rate, which leaves little room for any added feature to show value.

B was more accurate than A in 97 of the 183 months and still lost, because its mistakes were large and fell in the months that matter most. Its extra error averaged +0.171 per month on the 15 recession months and +0.017 on the other 168, about ten times larger. Target months in 1999 and 2001 account for 79% of B's net extra error.

![Model A and Model B recession probabilities, plotted at the target month they describe](figures/probability_timeline.png)

In mid 1999 Model B raised a confident false alarm. For June 1999 it gave a 76% chance of recession while A gave 30%, and no recession came. In 2001 it did the opposite. For May 2001, during an actual recession, B gave 16% and A gave 43%. The emotion features signaled a downturn that did not happen and then masked one that did.

Model B had lower average loss than A in a few stretches, including target months in 2000 and 2007, and its largest gain came in 2023–24. The yield curve inverted sharply in 2022–23 and Model A put the odds above 50% for months that turned out not to be recessions, while B pulled them down to about 20%. That adjustment leans on anger, which correlates 0.76 with the calendar year across all 612 months, so it may be a time trend that happened to point the right way at the end of the sample.

## 5. How certain the gap is

![Primary mean Brier difference with calendar block intervals](figures/primary_uncertainty.png)

Our first analysis resampled months as if each were independent and got a 95% interval of [0.015, 0.046] for the Brier difference, which excludes zero. That made the result look more certain than it is. Neighboring forecasts share almost all of their training data and recessions last for months, so errors arrive in clusters. Resampling whole calendar blocks keeps those clusters together. With 6, 12 and 24 month blocks the intervals widen to [0.003, 0.059], [−0.001, 0.061] and [−0.004, 0.058], and two of the three include zero. Approximate HAC p-values at lags of 5, 12 and 24 months are 0.040, 0.060 and 0.048. Whether the gap clears the usual 0.05 line depends on a setting we have no principled way to pick, so we report every setting we ran. Monthly forecasts of a persistent outcome need resampling that respects the calendar, and we should have started there.

These intervals hold the saved predictions fixed and leave out uncertainty from refitting, lyric matching and emotion scoring, so the true uncertainty is wider. Method details, including the circular block bootstrap with 10,000 draws and the calendar spaced Newey–West variance, are in the [paired inference notes](../paired_inference.md).

## 6. What we tried that did not work

Most of the project time went into getting lyrics we could defend using, and much of that work ended in dead ends. They are recorded here because they explain the shape of the final experiment.

Finding a lyrics source took several attempts. We looked at a Kaggle top 100 collection, the LYDIA dataset, the tmelo-uea year end files and a LyricsFreak song listing. Year end lists could not stand in for weekly charts, because picking songs by their final yearly rank uses chart information from later in the year. The MIT and CC0 labels on these repositories describe the compilation and say nothing about the rights to the lyrics, and the LyricsFreak source returned HTTP 403. We chose the OSF corpus because it alone records weekly chart dates and ranks, which let us tie each lyric to a specific chart slot.

We then tried to fill gaps from the LRCLIB and NetEase lyric APIs. That produced 925 candidate files, of which 616 looked like good metadata matches and 600 passed a text quality screen. None could be confirmed as the charting recording and their rights were no clearer than OSF's, so they stayed in a review queue and never entered the experiment. Two tmelo yearly files, for 2012 and 2015, failed structure checks, and we quarantined all 328 records from them instead of guessing at the columns.

Our first evidence policy admitted a lyric only with documented rights, a confirmed recording and verified language. It admitted zero songs. The experiment in this report runs under a separate exploratory policy, labeled as such, that accepts songs passing the automated screens for coursework use. The strict policy is still in the repository, unchanged.

The first coverage threshold was 90%. Only 130 months met it, far short of the 240 training months each forecast needs, and at 85% the number of possible forecasts was still zero. We measured the tradeoff at five thresholds without looking at any model output and moved to 70%, with 75% and 80% as checks.

We tried to close the featured artist gap through MusicBrainz. A 40 song pilot exposed four defects in our own matching classifier. It read compilation and reissue dates as original release dates, it let "Magic" match "Magic Number", it threw away guest credits stored in recording titles, and its score cutoff of 90 rejected correct featured credits, which MusicBrainz scores at 81 to 84. After the fixes the pilot corroborated 18 songs, left 22 ambiguous and found no conflicts. A second pilot on 40 fresh songs, with every setting frozen beforehand, corroborated 22. Its one conflict, Careless Whisper, was a false positive caused by the original 1984 pressing being absent from MusicBrainz, and its three misses came from soundtrack notes in Billboard titles. The method is good enough to sort songs for review but cannot confirm a recording, and we stopped before the full 81 minute screen to finish the core experiment.

Several plans from the pitch changed. The pitch named a BERT emotion model and we used a RoBERTa checkpoint trained on the same GoEmotions labels. It planned to cover 1959 to 2023 and nine recessions, and the lyrics only start in 1973. It planned a hand check of emotion scores, which we did not do.

The pipeline also hit bugs that tests had not caught. The first real call to the emotion model failed because the model expected a batch dimension. A manifest writer crashed on a mix of relative and absolute paths, which a smoke run caught before the full job. A readiness test expected 54 possible forecasts while the code produced 57. Working the dates out by hand showed the code was right and the test had counted the six month horizon as six eligible observations instead of six calendar months. Later, a one line edit to the scoring code changed its hash and invalidated every cached emotion score. We handled that by comparing a partial rerun against the old cache instead of spending another 50 minutes on a full run.

The first uncertainty analysis treated months as independent, which Section 5 shows was too optimistic. Peer reviewers reported results from ridge regression, single emotion models, detrended features and other lags, but without code or outputs we could check, so none of those appear here as findings.

<div class="page-break"></div>

## 7. Why we found nothing, and what it teaches

A null result is more useful when its likely causes are understood. We cannot prove which of the following explains ours, but each is plausible and each applies well beyond song lyrics.

Overfitting is one possible explanation. Each training window held 46 to 61 recession months from the recessions of 1973 to 1991, or 5.75–7.625 events per parameter counting the intercept, which is thin for an eight parameter Probit. With that little data, an emotion that happened to move with the training recessions can get a weight that does not hold in 1999 or 2001. The diagnostics do not prove overfitting, but they are consistent with it: Model B put probabilities between 30% and 80% on 44 evaluated months, and only one of them was a recession. The evaluation side is thin as well. The 183 forecasts contain three recessions, which limits how firmly the test can show anything in either direction.

Changing coverage is another possible explanation. Coverage fell after 2000 largely because songs with shortened artist credits were held back for review, and featured artists became common in the same years. The songs we could score in 2015 are a different slice of the chart than the songs in 1985, so a feature can track the changing mix of songs as easily as a changing mood. Anger's 0.76 correlation with the calendar year fits this explanation, though it does not prove it. Alternative data needs to be checked for time trends and shifts in what it covers before it is tested as a predictor, because a model will fit either one.

We never confirmed that the emotion model reads lyrics correctly. GoEmotions was trained on Reddit comments. Lyrics are full of repetition and metaphor, and singers often voice a character. The pitch planned a hand check of emotion scores on a sample of lyrics, and we did not get to it. Until someone does, "lyric emotion does not predict recessions" and "the classifier does not measure lyric emotion" produce the same result, and we cannot tell them apart. This is the largest gap in the project and one of the cheapest to close.

Tests protect the code, and only real runs check the measurement. The suite had 175 passing tests when the first real song reached the emotion model and failed, because every test had used a synthetic stand in. After the cache was invalidated we reran 7,490 songs and they matched the old scores exactly, but the other 8,800 have not been rerun under the current code. Tests and hashes kept the code consistent with itself. They could not tell us whether the numbers coming out of it meant what we wanted them to mean.

Data access shaped the study more than we expected. With the strict policy admitting zero songs, every result here depends on the exploratory policy. Anyone repeating the study should secure lyric access before building the model.

Some process choices held up and are worth keeping. Timing and pairing rules were fixed before any music data existed, and the coverage threshold and the six emotions were chosen before any forecast was scored, so the negative result cannot be blamed on tuning. The repository has 228 tests on main, including a synthetic end to end run, and saved probabilities rebuild to within 5e-16. Teammates reproduced results in each pull request before merging, which caught several overstated claims before they reached this report.

The next steps are ordered by how much each would change what we can claim. Any new variant should be declared before its results are seen, or labeled post hoc.

1. Review and recover the songs with shortened artist credits. If they pass review, coverage in the 2000s and 2010s could rise to about 92%, the number of paired forecasts could roughly double, and the full 2008–09 recession could enter the test. A 40 song MusicBrainz pilot suggests this is feasible but is only good for triage so far. Reviewing the top 322 flagged songs by chart weight would recover half of the flagged weight.
2. Hand check GoEmotions on 100 to 200 lyrics to separate "no signal" from "bad measurement".
3. Replace the six emotions with one sentiment index declared in advance. Three parameters instead of eight gives more than 15 recession months per parameter.
4. Test lagged emotions and month to month changes. We only used levels, and mood may lead or lag the economy.
5. Move to a 12 month horizon and find lyrics reaching back toward 1959, which would add more recessions to learn from.

## 8. Yield spread check

TA feedback on our pitch raised the question of how the spread enters the model. Both models use it as a continuous number and never as a 1/0 inversion flag. The three months below were all inverted, so a flag would score them the same, yet Model A trained on the full history gives each a different probability. The [spread notes](../yield_spread_followup.md) have the details.

| Predictor month t | Spread (pp) | P(recession at t+6) | Recession at t+6? |
|---|---:|---:|---|
| October 1973 | −0.43 | 39.4% | Yes |
| December 2006 | −0.29 | 38.9% | No |
| January 2023 | −1.01 | 47.2% | No |

Across all 630 Model A forecasts, a more inverted curve goes with a higher predicted probability. The gray lines show the model at four points in time.

![Yield spread and predicted recession probability for the 630 Model A forecasts](figures/spread_vs_probability.png)

Those lines differ because the model is refit every month, so its coefficients drift as new data arrives.

![Model A intercept and spread coefficient at each monthly refit](figures/refit_coefficients.png)

Over time, the probability rises around each recession, but since 1990 it has peaked at only about 30% to 45% around them. The higher peak in 2023–24 was a false alarm.

![Model A recession probability plotted at the target month, with recession months shaded](figures/yield_spread_timeline.png)

As one extra test we compared spread only against spread plus its one month change (Δspread), refit monthly on the same 629 months from November 1973 to March 2026, which include 69 recession months across seven recessions, with no tuning.

Δspread lowered the Brier score from 0.0944 to 0.0924 and was slightly better on every metric, but every interval includes zero and the HAC p-values are 0.41 to 0.46. The table splits the Brier difference (Δspread model minus spread only, so negative favors Δspread) by whether the economy was in recession at t and at t+6.

| Economy at t → at t+6 | Months | Mean difference | Share of net gain |
|---|---:|---:|---:|
| Expansion → expansion | 522 | −0.0001 | 5% |
| Expansion → recession (early warning) | 33 | −0.0213 | 56% |
| Recession → recession | 36 | −0.0471 | 135% |
| Recession → expansion (recovery) | 38 | +0.0318 | −96% |

Early warning months, when the economy was expanding at t and in recession at t+6, supply 56% of the net gain. Months already in recession at t supply 39%, because continuing recessions help the most and recoveries give most of that back. There is no reliable gain, and no basis for calling the change a leading or a coincident signal. This is a separate test on a different sample, and Model A and the 183 month music comparison are unchanged.

## 9. Team contributions

Based on the commit history, Kiran built the economic data preparation, Model A and its backtest, the lyric matching and audit pipeline, the MusicBrainz pilots, the emotion scoring runs and most of the project documentation. Keefer built the calendar block bootstrap, the HAC tests and average precision, and aligned and rewrote the final report.

Nathan assembled the Billboard Hot 100 chart dataset and wrote the script that merges it. Nathan also carried out the yield spread check in Section 8, following up on the TA feedback. That work covered the worked examples, the three spread figures, the comparison of spread only against spread plus Δspread, its tests and the written spread notes.

## 10. Reproducing the results

From the repository root after `pip install -e .`, with new output paths:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
python scripts/verify_saved_results.py --output <new>.json
python scripts/run_paired_inference.py --out <new>.json
python scripts/make_research_figures.py --out <new dir>
python scripts/run_spread_change_comparison.py --out <new dir>
```

These work from the [saved predictions](../results/exploratory_primary_cov70/predictions.csv) and do not refit the models or rerun the emotion model. On December 18, 2026 all 228 tests passed, the verifier output matched [the saved copy](../results/closeout_verification.json), and the inference output was identical to [the saved file](../results/paired_inference.json). A full lyric rerun needs raw sources and model weights that are not in the repository. The README in the submission folder gives every step, including how to rebuild the economic data and the Model A backtest from the raw FRED files.

<div class="page-break"></div>

## Appendix A. Full numbers for all three samples

The 75% and 80% dates are subsets of the primary dates, and the stricter samples drop whole episodes. Recession months by episode (2001, 2008–09, 2020) are 8, 5 and 2 at 70%, 7, 0 and 2 at 75%, and 4, 0 and 0 at 80%.

| Sample | n / positives / episodes | A Brier | B Brier | B−A | A ROC-AUC | B ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| 70% primary | 183 / 15 / 3 | 0.0904 | 0.1202 | +0.029867 | 0.6462 | 0.4306 |
| 75% sensitivity | 102 / 9 / 2 | 0.0740 | 0.1146 | +0.040664 | 0.8722 | 0.5424 |
| 80% sensitivity | 45 / 4 / 1 | 0.0640 | 0.1206 | +0.056555 | 0.9878 | 0.7012 |

Average precision is computed stepwise. A forecast that gives every month the same score has average precision equal to the evaluation prevalence, shown as the reference.

| Sample | A average precision | B average precision | Reference |
|---|---:|---:|---:|
| 70% primary | 0.1688 | 0.0722 | 0.0820 |
| 75% sensitivity | 0.6295 | 0.1000 | 0.0882 |
| 80% sensitivity | 0.9167 | 0.1604 | 0.0889 |

95% intervals for the mean Brier difference, B minus A, from a circular calendar block bootstrap with 10,000 draws:

| Sample | 6 month blocks | 12 month blocks | 24 month blocks |
|---|---|---|---|
| 70% | [0.003055, 0.059422] | [−0.000991, 0.061378] | [−0.003891, 0.058321] |
| 75% | [0.005031, 0.084646] | [0.003819, 0.086938] | [0.004438, 0.077902] |
| 80% | [−0.001972, 0.133719] | [−0.002745, 0.145452] | [−0.002191, 0.142801] |

Approximate two sided HAC p-values for the same difference:

| Sample | Lag 5 | Lag 12 | Lag 24 |
|---|---:|---:|---:|
| 70% | 0.039930 | 0.059871 | 0.047918 |
| 75% | 0.045109 | 0.051270 | 0.024629 |
| 80% | 0.091107 | 0.100313 | 0.096629 |

On the primary dates the training rate reference scores 0.0829708 and full history Model A scores 0.0847541. A post hoc run that drops the March and April 2020 targets leaves 181 forecasts, with A at 0.0865 and B at 0.1155. Saved metrics: [70%](../results/exploratory_primary_cov70/metrics.json), [75%](../results/exploratory_sensitivity_cov75/metrics.json), [80%](../results/exploratory_sensitivity_cov80/metrics.json).

## References

1. Federal Reserve Bank of St. Louis, FRED: [GS10](https://fred.stlouisfed.org/series/GS10), [TB3MS](https://fred.stlouisfed.org/series/TB3MS), [USREC](https://fred.stlouisfed.org/series/USREC). Local snapshots are recorded in the [data manifest](../data_manifest.json).
2. [Weekly Billboard Hot 100 archive](https://github.com/mhollingshead/billboard-hot-100).
3. [OSF historical lyrics corpus](https://osf.io/2k7ut/). No raw lyric text is included in this repository.
4. [SamLowe/roberta-base-go_emotions model card](https://huggingface.co/SamLowe/roberta-base-go_emotions).
5. [statsmodels Probit documentation](https://www.statsmodels.org/stable/generated/statsmodels.discrete.discrete_model.Probit.html).
6. Harvey, C. R. (1986). *Recovering Expectations of Consumption Growth from an Equilibrium Model of the Term Structure of Interest Rates*. PhD dissertation, University of Chicago. [Link](https://people.duke.edu/~charvey/research.htm).
7. Estrella, A., & Mishkin, F. S. (1998). Predicting U.S. recessions: Financial variables as leading indicators. *Review of Economics and Statistics*, 80(1), 45–61. [Link](https://www.nber.org/papers/w5379).
8. Zullow, H. M. (1991). Pessimistic rumination in popular songs and newsmagazines predict economic recession via decreased consumer optimism and spending. *Journal of Economic Psychology*, 12(3), 501–526. [Link](https://www.sciencedirect.com/science/article/abs/pii/016748709190029S).
9. De Lucio, J., & Palomeque, M. (2023). Music preferences as an instrument of emotional self-regulation along the business cycle. *Journal of Cultural Economics*, 47(2), 181–204. [Link](https://doi.org/10.1007/s10824-022-09454-7).
10. Foramitti, M., Nater, U. M., Lamm, C., & Martins, M. (2025). Societal crises disrupt long-term increases in stress, negativity, and simplicity in US Billboard song lyrics from 1973 to 2023. *Scientific Reports*, 15. [Link](https://www.nature.com/articles/s41598-025-28327-5).
11. Demszky, D., et al. (2020). GoEmotions: A dataset of fine-grained emotions. *ACL 2020*. [Link](https://aclanthology.org/2020.acl-main.372/).

Code is in [src/music_recession/](../../src/music_recession/), with the paired models in [music_model.py](../../src/music_recession/music_model.py) and the uncertainty analysis in [inference.py](../../src/music_recession/inference.py). Review history is in pull requests [#1](https://github.com/kirankigi5/music_as_recession_alternate_data/pull/1), [#2](https://github.com/kirankigi5/music_as_recession_alternate_data/pull/2) and [#5](https://github.com/kirankigi5/music_as_recession_alternate_data/pull/5). The [archival research report](../COMPLETE_RESEARCH_REPORT.md) keeps the full development history.
