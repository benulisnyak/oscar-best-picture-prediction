from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "oscars_best_picture_2000_2026_master.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

RANDOM_STATE = 42
HOLDOUT_YEARS = [2022, 2023, 2024, 2025, 2026]
MIN_TRAIN_YEARS = 5
DEFAULT_TARGET_YEAR = 2026

BASE_FEATURES = [
    "budget_2026_usd",
    "box_office_2026_usd",
    "rt_avg_out_of_10",
    "rt_review_count",
    "drama",
    "percentage_return",
]

RANK_FEATURE_SOURCES = [
    "budget_2026_usd",
    "box_office_2026_usd",
    "rt_avg_out_of_10",
    "rt_review_count",
    "percentage_return",
]

MODEL_NAMES = ["logistic_regression", "gradient_boosting"]
