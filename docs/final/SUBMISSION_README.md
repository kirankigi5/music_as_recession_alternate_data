# Can Popular Music Predict U.S. Recessions?

Team 5 final submission, NYU Courant, Predictive Analytics, Fall 2026.
Keefer Wu, Nathan Starkman, Kiran Reddy Bhumireddy.

We tested whether emotions in Billboard Hot 100 lyrics improve six month ahead recession forecasts beyond the Treasury yield spread. They did not: on 183 paired forecasts the Brier score rose from 0.0904 to 0.1202. The detailed report explains the result and why it came out that way.

## What is in this folder

| Folder | Contents |
|---|---|
| `1_Detailed_Project_Report` | The full report in Word and PDF |
| `2_Short_Research_Paper` | The IEEE conference paper as a PDF, with its LaTeX source and figures |
| `3_Data` | Every dataset used, with its own README describing each file |
| `4_Source_Code` | The complete code repository, ready to run |
| `5_Presentation` | The final presentation slides as a PDF |

The code is also on GitHub at https://github.com/kirankigi5/music_as_recession_alternate_data.

## Requirements

Python 3.9 or newer (we tested 3.9.6 on macOS) and about 500 MB of disk space for the environment. No GPU and no network access are needed for steps 1 to 7. Step 8 needs the raw lyrics, a model download and about an hour of CPU time.

## Setup

Open a terminal in the code folder and create an environment:

```sh
cd 4_Source_Code/music_as_recession_alternate_data
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e . pytest
```

This installs numpy, scipy, statsmodels and matplotlib. Run every command below from this folder with the environment active. Commands that write output take a new folder or file name, and they refuse to overwrite one that already exists, so pick a fresh name each time.

## Step 1. Run the tests

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
```

Expected: `228 passed`, in under a minute. The tests use synthetic data where the emotion model would be needed, so nothing is downloaded.

## Step 2. Prepare the economic data from the raw FRED files

```sh
python -m music_recession.economic --fred fredgraph.csv --gs10-check GS10.csv \
    --output /tmp/economic_check.csv --manifest /tmp/economic_check.json
cmp /tmp/economic_check.csv data/processed/economic_monthly.csv && echo identical
```

This computes the spread (GS10 minus TB3MS) and the recession label six months ahead for 876 months. Expected: `identical`.

## Step 3. Run the Model A backtest

```sh
python -m music_recession.backtest --data data/processed/economic_monthly.csv \
    --config config/baseline.json --output-dir /tmp/model_a_backtest
```

This refits the spread only Probit every month from October 1973 to March 2026. Expected: 630 forecasts, Brier score 0.094921, ROC-AUC 0.720. Probabilities match `reports/baseline_backtest/forecasts.csv` to about 1e-15; the last digit can differ across library versions.

## Step 4. Check the Model A versus Model B results

```sh
python scripts/verify_saved_results.py
```

This recomputes the scores from the saved predictions of the music experiment without refitting. Expected for the 70% primary sample: 183 forecasts, 15 recession months, Model A Brier 0.0904 and ROC-AUC 0.646, Model B Brier 0.1202 and ROC-AUC 0.431, training rate reference 0.0830. The 75% and 80% samples follow in the same output.

## Step 5. Reproduce the uncertainty analysis

```sh
python scripts/run_paired_inference.py --out /tmp/paired_check.json
cmp /tmp/paired_check.json docs/results/paired_inference.json && echo identical
```

This runs the calendar block bootstrap (10,000 draws) and the HAC tests. Expected: `identical`. The primary 95% intervals for B minus A are [0.003, 0.059], [−0.001, 0.061] and [−0.004, 0.058] for 6, 12 and 24 month blocks.

## Step 6. Rebuild the figures

```sh
python scripts/make_research_figures.py --out /tmp/figures_check
```

Expected: ten PNG figures, matching those in `docs/figures/music_recession/`.

## Step 7. Run the yield spread check

```sh
python scripts/run_spread_change_comparison.py --out /tmp/spread_check
```

This compares the spread alone with the spread plus its one month change on 629 months. Expected: Brier 0.094374 for spread only and 0.092382 with the change.

## Step 8 (optional). Rerun the lyric pipeline from raw lyrics

Steps 1 to 7 start from the saved emotion features. Producing those features from raw lyrics takes the following, and we have not repeated it from a clean copy of the repository.

1. Download `osf_lyrics.csv` from OSF project https://osf.io/2k7ut/ and place it at `data/raw/lyrics/osf_lyrics.csv`. Check that its SHA-256 is `7820fd555b22a56a33dd128790e5c6d5414d4706919c02340a00d74213e1cc88`.
2. Install the emotion model packages with `python -m pip install -e '.[music]'`, which adds torch and transformers. The model weights download on first use.
3. Install `langid==1.1.6` into `data/raw/osf_source_review/python_deps` for the language screen, as described at the top of `scripts/audit_osf_evidence.py`.
4. Run the lyric audit with `python -m music_recession.lyrics_audit --output reports/lyrics_validation/<new run>`. This step reads a song inventory, `data/metadata/song_lyrics_inventory.csv`, that came from our earlier lyric collection and is not in the repository, so it has to be rebuilt from the Billboard and OSF files first.
5. Run the language and recording screen with `python scripts/audit_osf_evidence.py --output reports/osf_source_review/<new run>`.
6. Score the songs and run both models:

```sh
python scripts/run_exploratory_comparison.py --output-dir <new folder> \
    --audit-dir reports/lyrics_validation/<run from 4> \
    --screen reports/osf_source_review/<run from 5>/candidate_evidence.csv \
    --cache-dir <new cache folder>
```

Add `--coverage-threshold 0.75` or `0.80` for the sensitivity samples, and `--limit 20` for a quick smoke run. The full run scored 16,290 songs in about 50 minutes on a laptop CPU. The cache lets the 75% and 80% runs reuse the scores. `docs/closeout_validation.md` records the details and the known provenance gap: 8,800 cached scores were never rerun under the current version of the scoring code.

## Rebuilding the report and paper

The report source is `docs/final/report.md` and the paper source is `docs/final/paper/team5_ieee_paper.tex`. With the export packages from `docs/final/requirements-export.txt`, pandoc and a LaTeX installation, this rebuilds the whole submission folder:

```sh
python scripts/package_deliverables.py --out <new folder> --presentation <path to slides PDF>
```

## Where things are in the code

| Path | Purpose |
|---|---|
| `src/music_recession/economic.py` | FRED preparation, spread and six month target |
| `src/music_recession/baseline.py`, `backtest.py` | Model A Probit and its expanding window backtest |
| `src/music_recession/lyrics_audit.py`, `music_preparation.py` | Lyric matching, screening, weighting and monthly coverage |
| `src/music_recession/emotions.py` | GoEmotions scoring, chunking and the score cache |
| `src/music_recession/music_model.py` | Paired Model A and Model B fits on identical rows |
| `src/music_recession/inference.py` | Calendar block bootstrap, HAC tests and average precision |
| `scripts/` | Command line entry points used in the steps above |
| `tests/` | The 228 tests |
| `config/` | Model settings, data policies and matching tables |
| `docs/results/` | Saved predictions and metrics for every run |
