from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _finish_plot(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_model_metric(summary_df: pd.DataFrame, metric_col: str, title: str, output_path: Path) -> None:
    plot_df = summary_df.sort_values(metric_col, ascending=False)

    plt.figure(figsize=(8, 5))
    plt.bar(plot_df["model"], plot_df[metric_col])
    plt.ylim(0, max(1.0, plot_df[metric_col].max() * 1.15))
    plt.title(title)
    plt.ylabel(metric_col.replace("_", " ").title())
    plt.xlabel("Model")

    for idx, value in enumerate(plot_df[metric_col]):
        plt.text(idx, value + 0.02, f"{value:.3f}", ha="center")

    _finish_plot(output_path)


def plot_cumulative_accuracy(yearly_df: pd.DataFrame, title: str, output_path: Path) -> None:
    plt.figure(figsize=(9, 5))

    for model_name, model_df in yearly_df.groupby("model"):
        model_df = model_df.sort_values("ceremony_year").copy()
        model_df["cumulative_accuracy"] = model_df["correct"].expanding().mean()
        plt.plot(model_df["ceremony_year"], model_df["cumulative_accuracy"], marker="o", label=model_name)

    plt.title(title)
    plt.xlabel("Ceremony year")
    plt.ylabel("Cumulative winner-pick accuracy")
    plt.ylim(0, 1)
    plt.legend()
    _finish_plot(output_path)


def plot_target_year_predictions(pred_df: pd.DataFrame, target_year: int, output_path: Path) -> None:
    pivot_df = pred_df.pivot(index="film", columns="model", values="pred_win_prob").fillna(0)
    pivot_df = pivot_df.sort_values(list(pivot_df.columns), ascending=False)

    ax = pivot_df.plot(kind="bar", figsize=(11, 6))
    ax.set_title(f"Predicted Best Picture win probabilities for {target_year}")
    ax.set_xlabel("Film")
    ax.set_ylabel("Predicted win probability")
    ax.legend(title="Model")
    plt.xticks(rotation=45, ha="right")
    _finish_plot(output_path)


def plot_feature_importance(importance_df: pd.DataFrame, title: str, output_path: Path, top_n: int = 10) -> None:
    plot_df = importance_df.head(top_n).iloc[::-1]

    plt.figure(figsize=(9, 6))
    plt.barh(plot_df["feature"], plot_df["importance"])
    plt.title(title)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    _finish_plot(output_path)


def plot_logistic_coefficients(coef_df: pd.DataFrame, title: str, output_path: Path, top_n: int = 10) -> None:
    plot_df = coef_df.head(top_n).iloc[::-1]

    plt.figure(figsize=(9, 6))
    plt.barh(plot_df["feature"], plot_df["coefficient"])
    plt.title(title)
    plt.xlabel("Coefficient")
    plt.ylabel("Feature")
    _finish_plot(output_path)
