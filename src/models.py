from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.config import RANDOM_STATE


def build_logistic_regression_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_gradient_boosting_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=300,
                    learning_rate=0.03,
                    max_depth=2,
                    min_samples_leaf=3,
                    subsample=0.8,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def fit_model(model_name: str, train_df: pd.DataFrame, feature_cols: list[str]) -> Pipeline:
    X_train = train_df[feature_cols]
    y_train = train_df["won"]

    if model_name == "logistic_regression":
        model = build_logistic_regression_model()
        model.fit(X_train, y_train)
        return model

    if model_name == "gradient_boosting":
        model = build_gradient_boosting_model()
        sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
        model.fit(X_train, y_train, model__sample_weight=sample_weight)
        return model

    raise ValueError(f"Unsupported model name: {model_name}")


def extract_logistic_coefficients(model: Pipeline, feature_cols: list[str]) -> pd.DataFrame:
    logreg = model.named_steps["model"]
    coefficients = pd.DataFrame(
        {
            "feature": feature_cols,
            "coefficient": logreg.coef_[0],
            "odds_ratio": np.exp(logreg.coef_[0]),
        }
    )
    return coefficients.sort_values("coefficient", ascending=False).reset_index(drop=True)


def extract_gradient_boosting_importance(model: Pipeline, feature_cols: list[str]) -> pd.DataFrame:
    tree_model = model.named_steps["model"]
    importances = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": tree_model.feature_importances_,
        }
    )
    return importances.sort_values("importance", ascending=False).reset_index(drop=True)
