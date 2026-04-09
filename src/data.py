from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = [
    "ceremony_year",
    "film",
    "won",
    "budget_2026_usd",
    "box_office_2026_usd",
    "rt_avg_out_of_10",
    "rt_review_count",
    "drama",
    "percentage_return",
]


def load_dataset(csv_path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    numeric_cols = [col for col in REQUIRED_COLUMNS if col not in {"film"}]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["ceremony_year", "film", "won"]).copy()
    df["ceremony_year"] = df["ceremony_year"].astype(int)
    df["won"] = df["won"].astype(int)
    df["drama"] = df["drama"].astype(int)

    return df


def build_dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("ceremony_year")
        .agg(
            nominee_count=("film", "size"),
            winner_count=("won", "sum"),
            avg_rt_score=("rt_avg_out_of_10", "mean"),
            avg_rt_review_count=("rt_review_count", "mean"),
        )
        .reset_index()
    )

    winners = (
        df.loc[df["won"] == 1, ["ceremony_year", "film"]]
        .rename(columns={"film": "winner"})
        .reset_index(drop=True)
    )

    return summary.merge(winners, on="ceremony_year", how="left")
