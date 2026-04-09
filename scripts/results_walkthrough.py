from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_saved_outputs(project_root: Path) -> dict[str, pd.DataFrame]:
    tables_dir = project_root / "results" / "tables"
    return {
        "dataset_summary": pd.read_csv(tables_dir / "dataset_summary.csv"),
        "holdout_summary": pd.read_csv(tables_dir / "holdout_model_summary.csv"),
        "rolling_summary": pd.read_csv(tables_dir / "rolling_backtest_model_summary.csv"),
        "predictions_2026": pd.read_csv(tables_dir / "predictions_2026.csv"),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    outputs = load_saved_outputs(project_root)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", lambda value: f"{value:.3f}" if isinstance(value, float) else str(value))

    print("=" * 80)
    print("OSCAR BEST PICTURE PROJECT WALKTHROUGH")
    print("=" * 80)
    print()

    print("Dataset summary")
    print("-" * 80)
    print(outputs["dataset_summary"].to_string(index=False))
    print()

    print("Holdout model comparison")
    print("-" * 80)
    print(outputs["holdout_summary"].to_string(index=False))
    print()

    print("Rolling backtest model comparison")
    print("-" * 80)
    print(outputs["rolling_summary"].to_string(index=False))
    print()

    print("2026 prediction table")
    print("-" * 80)
    prediction_table = outputs["predictions_2026"].sort_values(
        ["model", "pred_win_prob"],
        ascending=[True, False],
    )
    print(prediction_table.to_string(index=False))


if __name__ == "__main__":
    main()
