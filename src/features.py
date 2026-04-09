from __future__ import annotations

import pandas as pd

from src.config import BASE_FEATURES, RANK_FEATURE_SOURCES


def add_year_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in RANK_FEATURE_SOURCES:
        df[f"{col}_rank_pct"] = df.groupby("ceremony_year")[col].rank(
            method="average",
            pct=True,
        )
        df[f"{col}_rank_desc_pct"] = df.groupby("ceremony_year")[col].rank(
            method="average",
            ascending=False,
            pct=True,
        )

    df["nominee_count"] = df.groupby("ceremony_year")["film"].transform("size")
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    expected = set(BASE_FEATURES)
    for col in RANK_FEATURE_SOURCES:
        expected.add(f"{col}_rank_pct")
        expected.add(f"{col}_rank_desc_pct")
    expected.add("nominee_count")

    missing_cols = sorted(expected.difference(df.columns))
    if missing_cols:
        raise ValueError(f"Missing engineered feature columns: {missing_cols}")

    excluded = {"film", "won", "ceremony_year"}
    return [col for col in df.columns if col not in excluded]
