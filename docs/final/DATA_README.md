# Data used in the project

Team 5, NYU Predictive Analytics, Fall 2026. Every file here is also inside `4_Source_Code/music_as_recession_alternate_data/` at the path given in brackets, which is where the code expects it. This folder is a copy for reading and grading.

## raw

These are the inputs the pipeline starts from.

`billboard_hot100_all.csv` [`billboard_hot100_all.csv`]. Every weekly Billboard Hot 100 chart from August 4, 1958 to October 10, 2026, 355,787 rows, from the [billboard-hot-100 archive](https://github.com/mhollingshead/billboard-hot-100). Columns are `date, song, artist, this_week, last_week, peak_position, weeks_on_chart`. The archive runs past the study period. The music sample uses only charts from January 1973 to December 2023, which contain 21,542 distinct songs, because the lyrics corpus covers those years.

`fredgraph.csv` [`fredgraph.csv`]. Monthly FRED export with `USREC`, `GS10` and `TB3MS`, ending September 2026. USREC starts in 1854 and the yields start in 1953.

`GS10.csv` [`GS10.csv`]. A second FRED download of GS10, used only to check that the yields in `fredgraph.csv` match.

## processed

`economic_monthly.csv` [`data/processed/economic_monthly.csv`]. Built from the two FRED files by `python -m music_recession.economic`. One row per predictor month from April 1953 to March 2026 (876 rows) with `predictor_month, target_month, USREC_t, GS10_t, TB3MS_t, spread_t, target_t`. `spread_t` is GS10 minus TB3MS in percentage points and `target_t` is USREC six calendar months later. `data_manifest.json` [`docs/data_manifest.json`] records the source file hashes.

## derived

Outputs of the experiment, kept so results can be checked without rerunning the emotion model.

`music_experiment/primary_cov70`, `sensitivity_cov75` and `sensitivity_cov80` [`docs/results/exploratory_*`]. One folder per coverage threshold. `monthly_features_and_coverage.csv` holds the six monthly emotion means (joy, sadness, fear, anger, nervousness, optimism), chart weights, coverage and an eligibility flag for each of the 612 months from 1973 to 2023. `predictions.csv` holds every scheduled forecast with its status, Model A and Model B probabilities, the actual label and the training window. `metrics.json` holds the scores, `calibration.csv` the calibration bins and `manifest.json` the input and code hashes.

`music_experiment/paired_inference.json` and `closeout_verification.json` [`docs/results/`]. The calendar block bootstrap intervals, HAC p-values and average precision, and the descriptive checks recomputed from the saved predictions.

`baseline_backtest` [`reports/baseline_backtest/`]. Model A alone on 630 months from October 1973 to March 2026, with forecasts, metrics and figures.

`spread_change` [`docs/results/supplementary_spread_change/`]. The supplementary comparison of spread only against spread plus its one month change.

## lyrics_matching

`missing_song_links_1973_2023.csv` [`reports/`]. The 632 chart songs still unresolved in the lyric recovery queue, either missing lyric text or waiting on a recording review, with their chart weight, status and search links.

`config/` [`config/`]. Alias and source tables used to match chart songs to lyric records (Kaggle, LYDIA, tmelo and OSF aliases), the lyric source registry `lyrics_sources.json`, and the strict and exploratory preparation policies.

## Not included

The raw lyrics are not distributed. They come from the OSF corpus of Foramitti et al. (2025), project [2k7ut](https://osf.io/2k7ut/). The file we used is `osf_lyrics.csv`, 1,256,141,520 bytes, SHA-256 `7820fd555b22a56a33dd128790e5c6d5414d4706919c02340a00d74213e1cc88`. It is 1.26 GB and its lyric text is under third party copyright, so we give its location and hash instead of a copy. The emotion model weights are downloaded from Hugging Face ([SamLowe/roberta-base-go_emotions](https://huggingface.co/SamLowe/roberta-base-go_emotions), revision `d75048347613a25d77de8cf6412eaae9fa7b26be`) when the full pipeline runs. No file in this submission contains lyric text.
