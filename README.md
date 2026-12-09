# CS 439 — ATP Court Surface Prediction (2015–2019)

## Research question
Does knowing the playing surface improve the ability to predict which ATP tennis player wins, beyond the players' ATP ranking difference?

## Quick start
1. Have Python 3.10+ installed.
2. Open a terminal in this folder (`CS439_Tennis_Project`).
3. Install packages: `python -m pip install -r requirements.txt`
4. Run: `python run_analysis.py`
5. Open the `results/` folder for charts and CSVs.

To use a Jupyter Notebook instead, start Jupyter (`jupyter notebook`) and open `run_in_notebook.ipynb`.

## Data
Five annual ATP match CSVs are provided in `data/`, covering seasons 2015–2019, derived from the public Jeff Sackmann historical ATP data archive. Columns include match winner, loser, rankings, court surface, date, and match score. Citation: https://github.com/JeffSackmann/tennis_atp . Honor the dataset's applicable license/attribution terms if redistributing or publishing the files.

To extend to 2020–2024, add annual CSVs and update the year range in `load_and_clean()` and the year-based train/test split in `fit_models()`; rerun and report the new results, not the 2019 test metrics.

## What happens
1. Load all five yearly CSVs.
2. Keep hard/clay/grass, positive and non-tied numerical ATP rankings, and remove walkovers (`W/O`) and duplicates.
3. Create EDA figures and surface/ranking-gap summaries.
4. Randomly assign Player A and Player B with a fixed seed (439); target = 1 if A won.
5. Compare: (a) higher-ranked-player baseline; (b) logistic regression based on rank advantage; (c) logistic regression with rank-by-surface interactions; (d) optional random forest.
6. Train on 2015–2018 and evaluate on untouched 2019 matches.
7. Save metrics (accuracy, precision, recall, F1, Brier), 2019 prediction CSV, accuracy by surface, and confusion matrices.

## Design and caveats
- **ATP rank: lower number means better.** `rank_advantage_a = rank_b - rank_a`: a positive value means Player A has the better rank.
- Winner/loser indicator is never used as a predictor: it creates the target only. Random assignment prevents label leakage from column order.
- Calendar `tourney_date` in some 2019 season matches is December 31, 2018; we use annual file membership as the season.
- The train/test boundary is a chronological *season* split (2015–2018 vs 2019). 2019 is not used for training or model fitting.
- Logistic regression interactions measure whether the usefulness of ranking gaps differs by surface. **They do not measure individual players' surface specialization** (a known limitation).
- In a symmetric player A/B setup, a pure surface-only term can create an artificial bias toward A or B. Accordingly the surface-aware logistic model uses rank × surface interactions **without a surface-only intercept**.
- The random forest is an optional nonlinear comparison; its probabilities may not be exactly symmetric when Player A and B are swapped.
- These results are not causal: playing surface is correlated with tournament field, schedule, and player selection.
- For rigorous future work, consider several held-out seasons, confidence intervals, and player-specific surface-history features.
- The earlier interim-report baseline included walkovers; these final-model outputs exclude walkovers and can differ slightly.

## Suggested report sections (individual assignment: 6–8 pages per rubric)
Motivation & research questions; source & licensing; cleaning summary; descriptive EDA with 2–3 charts; model and feature rationale; validation and metrics table; error analysis by surface; limitations & next steps; references.

## Outputs
- `cleaning_summary.csv`, `clean_matches.csv`
- `surface_summary.csv`, `year_surface_summary.csv`, `ranking_gap_summary.csv`
- `01_surface_win_rate.png`, `02_matches_by_surface.png`, `03_rank_gap_win_rate.png`
- `model_metrics_2019_test.csv`, `accuracy_by_surface_2019.csv`, `2019_test_predictions.csv`
- `04_model_comparison.png` and `confusion_*.png`

## Reproducibility
Uses fixed seed `439` for Player A/B assignment and random forest. All outputs are produced from included data. No API keys, external requests, or special software beyond the dependencies listed above.

## Reading the expanded code
The script is written as a step-by-step analysis with separate functions: reading yearly files, cleaning rows, summarizing surfaces, drawing charts, preparing Player A/B, creating model features, training models, evaluating predictions, and checking errors. The Jupyter notebook runs these steps separately so you can inspect each result.

The logistic models use `StandardScaler(with_mean=False)` and `fit_intercept=False` to preserve the intended symmetry when Player A and Player B are swapped. This is a small technical correction compared with the first version of the script.

**Important:** You should run the program yourself, inspect the charts and results, and write your own interpretation. This project is a starting implementation, not a guarantee of a particular grade.
