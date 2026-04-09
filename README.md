# Predicting Oscar Best Picture Winners

This repository is a cleaned-up version of a project I started from two separate model scripts: one logistic regression baseline and one gradient boosted trees model. I wanted to turn it into something that looks and feels more like a real machine learning project, so I reorganized the code, added a shared feature pipeline, and saved the backtest outputs and plots in one place. I also kept the repo fully Python-only, so the walkthrough lives in a normal script instead of a notebook.

The goal is straightforward: given the Best Picture nominees for a ceremony year, rank them by estimated probability of winning and see whether the top-ranked film matches the actual winner.

## Project question

Given a set of Best Picture nominees and a small group of film-level features, how well can a model identify the eventual Oscar winner?

## Data

The dataset in `data/oscars_best_picture_2000_2026_master.csv` includes every nominee in the file you provided, grouped by `ceremony_year`.

Each nominee row includes:

- whether the film won Best Picture
- budget adjusted to 2026 USD
- box office adjusted to 2026 USD
- Rotten Tomatoes average critic rating out of 10
- Rotten Tomatoes critic review count
- a drama flag
- percentage return based on budget and box office

I also added within-year percentile rank features for the numeric variables. That matters here because Best Picture is not really a standalone binary classification problem in the usual sense. Every film is competing against the other nominees from the same year, so relative position inside the nominee set is often more useful than the raw value by itself.

## Models

I kept the modeling side intentionally simple and readable:

1. **Logistic regression** as a linear baseline
2. **Gradient boosted trees** as a non-linear baseline with more flexibility

Both models are trained at the nominee level, but evaluation is done at the **year level** by selecting the nominee with the highest predicted probability in each ceremony year.

The repo includes two evaluation setups:

- a **final holdout** using 2022-2026 as the reserved test period
- a **rolling-origin backtest** that trains on all prior years and predicts the next year

I think the rolling backtest is the more honest result for this project, because it matches how the model would actually be used.

## Repository structure

```text
oscar-best-picture-prediction/
├── README.md
├── requirements.txt
├── run_analysis.py
├── data/
│   ├── oscars_best_picture_2000_2026_master.csv
│   └── data_dictionary.csv
├── scripts/
│   └── results_walkthrough.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   ├── features.py
│   ├── models.py
│   └── plots.py
└── results/
    ├── figures/
    └── tables/
```

## Main result

### Rolling-origin backtest

This is the main result I would point to for the project:

- **Gradient boosted trees**
  - winner-pick accuracy: **0.500**
  - nominee-level accuracy: **0.867**
  - nominee ROC AUC: **0.788**
  - nominee log loss: **0.360**
  - nominee Brier score: **0.098**

- **Logistic regression**
  - winner-pick accuracy: **0.455**
  - nominee-level accuracy: **0.762**
  - nominee ROC AUC: **0.758**
  - nominee log loss: **0.567**
  - nominee Brier score: **0.181**

So on the rolling backtest, the gradient boosted trees model is the stronger overall model in this repo.

### Final holdout (2022-2026)

On the final holdout years, both models picked the correct Best Picture winner in **40%** of the test years.

- **Gradient boosted trees** had stronger nominee-level accuracy and calibration:
  - nominee accuracy: **0.900**
  - nominee ROC AUC: **0.716**
  - nominee log loss: **0.314**
  - nominee Brier score: **0.079**

- **Logistic regression** had the higher holdout ROC AUC:
  - nominee accuracy: **0.820**
  - nominee ROC AUC: **0.813**
  - nominee log loss: **0.391**
  - nominee Brier score: **0.126**

I left both sets of results in the repo because the comparison is useful. The tree model wins the broader backtest, but the logistic model is still a good baseline and is easier to interpret.

## Feature takeaways

A few patterns showed up pretty consistently:

- the **within-year Rotten Tomatoes review count rank** was one of the strongest signals in both models
- **within-year Rotten Tomatoes average score rank** also mattered a lot
- relative **box office position** and **percentage return** helped more than I expected
- the raw **drama** flag barely mattered for the gradient boosting model

The full coefficient and importance tables are saved in:

- `results/tables/logistic_regression_coefficients.csv`
- `results/tables/gradient_boosting_feature_importance.csv`

## Key outputs

The main saved outputs are:

- `results/tables/holdout_model_summary.csv`
- `results/tables/rolling_backtest_model_summary.csv`
- `results/tables/holdout_yearly_winner_picks.csv`
- `results/tables/rolling_backtest_yearly_winner_picks.csv`
- `results/tables/predictions_2026.csv`
- `results/figures/rolling_backtest_winner_pick_accuracy.png`
- `results/figures/rolling_backtest_nominee_roc_auc.png`
- `results/figures/rolling_backtest_cumulative_accuracy.png`
- `results/figures/prediction_comparison_2026.png`
- `results/figures/gradient_boosting_feature_importance.png`
- `results/figures/logistic_regression_top_coefficients.png`

## How to run

### Option 1: run the full analysis

```bash
pip install -r requirements.txt
python run_analysis.py
```

### Option 2: print the saved results walkthrough

```bash
pip install -r requirements.txt
python scripts/results_walkthrough.py
```

## Notes

This is a deliberately small dataset, so I would not oversell the absolute predictive power here. There are only a couple hundred nominee rows, the feature set is narrow, and the Academy vote is influenced by a lot of context that is not in the file.

That said, I think the project still works well as a machine learning portfolio piece because it shows the full workflow clearly:

- data organization
- feature engineering
- baseline model comparison
- rolling backtesting
- saved plots and tables
- a repo structure that is easy to navigate
- no notebook dependency for the project walkthrough

I also kept the misses in the backtest instead of pretending the model is better than it is. For a project like this, I think that makes the result more credible.
