from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from src.models import fit_model


def predict_nominee_probabilities(model, df: pd.DataFrame, feature_cols: list[str], model_name: str) -> pd.DataFrame:
    out = df.copy()
    out["pred_win_prob"] = model.predict_proba(out[feature_cols])[:, 1]
    out["pred_label"] = model.predict(out[feature_cols])
    out["model"] = model_name
    return out


def pick_yearly_winners(pred_df: pd.DataFrame) -> pd.DataFrame:
    pred_idx = pred_df.groupby("ceremony_year")["pred_win_prob"].idxmax()
    actual_idx = pred_df.groupby("ceremony_year")["won"].idxmax()

    predicted = pred_df.loc[
        pred_idx,
        ["ceremony_year", "film", "pred_win_prob", "model"],
    ].rename(
        columns={
            "film": "predicted_winner",
            "pred_win_prob": "predicted_winner_probability",
        }
    )

    actual = pred_df.loc[
        actual_idx,
        ["ceremony_year", "film"],
    ].rename(columns={"film": "actual_winner"})

    summary = predicted.merge(actual, on="ceremony_year", how="left")
    summary["correct"] = summary["predicted_winner"] == summary["actual_winner"]
    return summary.sort_values(["model", "ceremony_year"]).reset_index(drop=True)


def summarize_nominee_metrics(pred_df: pd.DataFrame) -> dict[str, float]:
    y_true = pred_df["won"]
    y_prob = pred_df["pred_win_prob"]
    y_pred = pred_df["pred_label"]

    return {
        "nominee_accuracy": float(accuracy_score(y_true, y_pred)),
        "nominee_roc_auc": float(roc_auc_score(y_true, y_prob)),
        "nominee_log_loss": float(log_loss(y_true, y_prob)),
        "nominee_brier_score": float(brier_score_loss(y_true, y_prob)),
    }


def evaluate_holdout(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_names: list[str],
    holdout_years: list[int],
):
    train_df = df[~df["ceremony_year"].isin(holdout_years)].copy()
    test_df = df[df["ceremony_year"].isin(holdout_years)].copy()

    nominee_predictions = []
    yearly_predictions = []
    summary_rows = []

    for model_name in model_names:
        model = fit_model(model_name, train_df, feature_cols)
        pred_df = predict_nominee_probabilities(model, test_df, feature_cols, model_name)
        yearly_df = pick_yearly_winners(pred_df)
        metrics = summarize_nominee_metrics(pred_df)

        nominee_predictions.append(pred_df.assign(split="holdout"))
        yearly_predictions.append(yearly_df.assign(split="holdout"))
        summary_rows.append(
            {
                "split": "holdout",
                "model": model_name,
                "train_start_year": int(train_df["ceremony_year"].min()),
                "train_end_year": int(train_df["ceremony_year"].max()),
                "test_start_year": int(test_df["ceremony_year"].min()),
                "test_end_year": int(test_df["ceremony_year"].max()),
                "winner_pick_accuracy": float(yearly_df["correct"].mean()),
                **metrics,
            }
        )

    return (
        pd.concat(nominee_predictions, ignore_index=True),
        pd.concat(yearly_predictions, ignore_index=True),
        pd.DataFrame(summary_rows),
    )


def run_rolling_backtest(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_names: list[str],
    min_train_years: int,
):
    nominee_predictions = []
    yearly_predictions = []
    summary_rows = []

    years = sorted(df["ceremony_year"].unique())

    for model_name in model_names:
        model_nominee_predictions = []
        model_yearly_predictions = []

        for i, year in enumerate(years):
            if i < min_train_years:
                continue

            train_df = df[df["ceremony_year"] < year].copy()
            test_df = df[df["ceremony_year"] == year].copy()

            model = fit_model(model_name, train_df, feature_cols)
            pred_df = predict_nominee_probabilities(model, test_df, feature_cols, model_name)
            yearly_df = pick_yearly_winners(pred_df)

            model_nominee_predictions.append(pred_df.assign(split="rolling_backtest"))
            model_yearly_predictions.append(yearly_df.assign(split="rolling_backtest"))

        model_nominee_df = pd.concat(model_nominee_predictions, ignore_index=True)
        model_yearly_df = pd.concat(model_yearly_predictions, ignore_index=True)
        metrics = summarize_nominee_metrics(model_nominee_df)

        nominee_predictions.append(model_nominee_df)
        yearly_predictions.append(model_yearly_df)
        summary_rows.append(
            {
                "split": "rolling_backtest",
                "model": model_name,
                "train_start_year": int(df["ceremony_year"].min()),
                "train_end_year": int(model_yearly_df["ceremony_year"].max() - 1),
                "test_start_year": int(model_yearly_df["ceremony_year"].min()),
                "test_end_year": int(model_yearly_df["ceremony_year"].max()),
                "winner_pick_accuracy": float(model_yearly_df["correct"].mean()),
                **metrics,
            }
        )

    return (
        pd.concat(nominee_predictions, ignore_index=True),
        pd.concat(yearly_predictions, ignore_index=True),
        pd.DataFrame(summary_rows),
    )


def predict_target_year(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_names: list[str],
    target_year: int,
) -> pd.DataFrame:
    train_df = df[df["ceremony_year"] < target_year].copy()
    target_df = df[df["ceremony_year"] == target_year].copy()

    if train_df.empty:
        raise ValueError(f"No training rows exist before {target_year}.")
    if target_df.empty:
        raise ValueError(f"No nominee rows exist for {target_year}.")

    prediction_tables = []
    for model_name in model_names:
        model = fit_model(model_name, train_df, feature_cols)
        pred_df = predict_nominee_probabilities(model, target_df, feature_cols, model_name)
        pred_df = pred_df[["ceremony_year", "film", "won", "pred_win_prob", "model"]].copy()
        prediction_tables.append(pred_df)

    out = pd.concat(prediction_tables, ignore_index=True)
    return out.sort_values(["model", "pred_win_prob"], ascending=[True, False]).reset_index(drop=True)
