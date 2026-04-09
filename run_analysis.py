from __future__ import annotations

from src.config import (
    DATA_FILE,
    DEFAULT_TARGET_YEAR,
    FIGURES_DIR,
    HOLDOUT_YEARS,
    MIN_TRAIN_YEARS,
    MODEL_NAMES,
    TABLES_DIR,
)
from src.data import build_dataset_summary, load_dataset
from src.evaluation import evaluate_holdout, predict_target_year, run_rolling_backtest
from src.features import add_year_relative_features, get_feature_columns
from src.models import (
    extract_gradient_boosting_importance,
    extract_logistic_coefficients,
    fit_model,
)
from src.plots import (
    plot_cumulative_accuracy,
    plot_feature_importance,
    plot_logistic_coefficients,
    plot_model_metric,
    plot_target_year_predictions,
)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(DATA_FILE)
    df = add_year_relative_features(df)
    feature_cols = get_feature_columns(df)

    dataset_summary_df = build_dataset_summary(df)
    holdout_nominee_df, holdout_yearly_df, holdout_summary_df = evaluate_holdout(
        df,
        feature_cols,
        MODEL_NAMES,
        HOLDOUT_YEARS,
    )
    rolling_nominee_df, rolling_yearly_df, rolling_summary_df = run_rolling_backtest(
        df,
        feature_cols,
        MODEL_NAMES,
        MIN_TRAIN_YEARS,
    )
    target_year_predictions_df = predict_target_year(
        df,
        feature_cols,
        MODEL_NAMES,
        DEFAULT_TARGET_YEAR,
    )

    full_logistic_model = fit_model("logistic_regression", df, feature_cols)
    full_gradient_boosting_model = fit_model("gradient_boosting", df, feature_cols)
    logistic_coefficients_df = extract_logistic_coefficients(full_logistic_model, feature_cols)
    gradient_boosting_importance_df = extract_gradient_boosting_importance(
        full_gradient_boosting_model,
        feature_cols,
    )

    dataset_summary_df.to_csv(TABLES_DIR / "dataset_summary.csv", index=False)
    holdout_nominee_df.to_csv(TABLES_DIR / "holdout_nominee_predictions.csv", index=False)
    holdout_yearly_df.to_csv(TABLES_DIR / "holdout_yearly_winner_picks.csv", index=False)
    holdout_summary_df.to_csv(TABLES_DIR / "holdout_model_summary.csv", index=False)
    rolling_nominee_df.to_csv(TABLES_DIR / "rolling_backtest_nominee_predictions.csv", index=False)
    rolling_yearly_df.to_csv(TABLES_DIR / "rolling_backtest_yearly_winner_picks.csv", index=False)
    rolling_summary_df.to_csv(TABLES_DIR / "rolling_backtest_model_summary.csv", index=False)
    target_year_predictions_df.to_csv(TABLES_DIR / f"predictions_{DEFAULT_TARGET_YEAR}.csv", index=False)
    logistic_coefficients_df.to_csv(TABLES_DIR / "logistic_regression_coefficients.csv", index=False)
    gradient_boosting_importance_df.to_csv(TABLES_DIR / "gradient_boosting_feature_importance.csv", index=False)

    plot_model_metric(
        holdout_summary_df,
        "winner_pick_accuracy",
        "Holdout winner-pick accuracy by model",
        FIGURES_DIR / "holdout_winner_pick_accuracy.png",
    )
    plot_model_metric(
        holdout_summary_df,
        "nominee_roc_auc",
        "Holdout nominee ROC AUC by model",
        FIGURES_DIR / "holdout_nominee_roc_auc.png",
    )
    plot_model_metric(
        rolling_summary_df,
        "winner_pick_accuracy",
        "Rolling backtest winner-pick accuracy by model",
        FIGURES_DIR / "rolling_backtest_winner_pick_accuracy.png",
    )
    plot_model_metric(
        rolling_summary_df,
        "nominee_roc_auc",
        "Rolling backtest nominee ROC AUC by model",
        FIGURES_DIR / "rolling_backtest_nominee_roc_auc.png",
    )
    plot_cumulative_accuracy(
        rolling_yearly_df,
        "Rolling backtest cumulative winner-pick accuracy",
        FIGURES_DIR / "rolling_backtest_cumulative_accuracy.png",
    )
    plot_target_year_predictions(
        target_year_predictions_df,
        DEFAULT_TARGET_YEAR,
        FIGURES_DIR / f"prediction_comparison_{DEFAULT_TARGET_YEAR}.png",
    )
    plot_feature_importance(
        gradient_boosting_importance_df,
        "Gradient boosting feature importance",
        FIGURES_DIR / "gradient_boosting_feature_importance.png",
    )
    plot_logistic_coefficients(
        logistic_coefficients_df,
        "Logistic regression top coefficients",
        FIGURES_DIR / "logistic_regression_top_coefficients.png",
    )

    print("Analysis complete.")
    print()
    print("Saved tables:")
    print(f"- {TABLES_DIR / 'dataset_summary.csv'}")
    print(f"- {TABLES_DIR / 'holdout_nominee_predictions.csv'}")
    print(f"- {TABLES_DIR / 'holdout_yearly_winner_picks.csv'}")
    print(f"- {TABLES_DIR / 'holdout_model_summary.csv'}")
    print(f"- {TABLES_DIR / 'rolling_backtest_nominee_predictions.csv'}")
    print(f"- {TABLES_DIR / 'rolling_backtest_yearly_winner_picks.csv'}")
    print(f"- {TABLES_DIR / 'rolling_backtest_model_summary.csv'}")
    print(f"- {TABLES_DIR / f'predictions_{DEFAULT_TARGET_YEAR}.csv'}")
    print(f"- {TABLES_DIR / 'logistic_regression_coefficients.csv'}")
    print(f"- {TABLES_DIR / 'gradient_boosting_feature_importance.csv'}")
    print()
    print("Saved figures:")
    print(f"- {FIGURES_DIR / 'holdout_winner_pick_accuracy.png'}")
    print(f"- {FIGURES_DIR / 'holdout_nominee_roc_auc.png'}")
    print(f"- {FIGURES_DIR / 'rolling_backtest_winner_pick_accuracy.png'}")
    print(f"- {FIGURES_DIR / 'rolling_backtest_nominee_roc_auc.png'}")
    print(f"- {FIGURES_DIR / 'rolling_backtest_cumulative_accuracy.png'}")
    print(f"- {FIGURES_DIR / f'prediction_comparison_{DEFAULT_TARGET_YEAR}.png'}")
    print(f"- {FIGURES_DIR / 'gradient_boosting_feature_importance.png'}")
    print(f"- {FIGURES_DIR / 'logistic_regression_top_coefficients.png'}")


if __name__ == "__main__":
    main()
