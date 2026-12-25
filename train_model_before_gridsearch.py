"""Train and evaluate the wildfire detection classifier.

Training period: 2023-2024
Testing period: 2025 (chronological holdout)

The target represents a NASA FIRMS detection in a grid cell on a day.
It is not ground-truth proof that a fire did or did not occur.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "fire_weather_dataset_2023_2025.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "wildfire_risk_model.joblib"
METRICS_PATH = MODEL_DIR / "model_evaluation_2025.txt"
IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"

TARGET_COLUMN = "fire_detected"
FEATURE_COLUMNS = [
    "grid_lat",
    "grid_lon",
    "temperature_2m_mean",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "precipitation_sum",
    "month",
    "day_of_year",
]


def main() -> int:
    print("=" * 68)
    print("WILDFIRE RISK MODEL — TRAINING AND EVALUATION")
    print("=" * 68)

    if not DATA_PATH.exists():
        print(f"ERROR: Dataset not found: {DATA_PATH}")
        return 1

    print(f"\n[1/5] Loading dataset: {DATA_PATH.relative_to(PROJECT_DIR)}")
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded rows: {len(df):,}")

    required_columns = ["date", TARGET_COLUMN, *FEATURE_COLUMNS]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print("ERROR: Required columns are missing:", ", ".join(missing_columns))
        return 1

    # Parse dates and create a year field only for chronological splitting.
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        print("ERROR: Some date values could not be parsed.")
        return 1

    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if df[TARGET_COLUMN].isna().any() or not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        print("ERROR: Target must contain only binary values 0 and 1.")
        return 1

    # All model inputs must be numeric. Imputer handles missing numeric inputs,
    # but non-numeric values are treated as an input-data error.
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["year"] = df["date"].dt.year
    years = sorted(df["year"].unique().tolist())
    if not {2023, 2024, 2025}.issubset(set(years)):
        print(f"ERROR: Expected data for 2023, 2024 and 2025. Found: {years}")
        return 1

    print("\n[2/5] Preparing chronological training and test sets...")
    train_df = df[df["year"].isin([2023, 2024])].copy()
    test_df = df[df["year"] == 2025].copy()

    if train_df.empty or test_df.empty:
        print("ERROR: Training or test split is empty.")
        return 1

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].astype(int)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].astype(int)

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        print("ERROR: Both training and test sets must contain classes 0 and 1.")
        return 1

    print(f"Training rows (2023-2024): {len(X_train):,}")
    print(f"Testing rows  (2025):      {len(X_test):,}")
    print("\nTraining target distribution:")
    print(y_train.value_counts().sort_index().rename(index={0: "No detection (0)", 1: "Detection (1)"}).to_string())
    print("\nTest target distribution:")
    print(y_test.value_counts().sort_index().rename(index={0: "No detection (0)", 1: "Detection (1)"}).to_string())

    print("\n[3/5] Building and training Random Forest pipeline...")
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=18,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    print("Model training completed.")

    print("\n[4/5] Evaluating on unseen 2025 data...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["No FIRMS detection (0)", "FIRMS detection (1)"],
        zero_division=0,
    )

    print("\nConfusion Matrix (rows=actual, columns=predicted):")
    print("                    Predicted 0   Predicted 1")
    print(f"Actual 0             {matrix[0, 0]:10,d}   {matrix[0, 1]:10,d}")
    print(f"Actual 1             {matrix[1, 0]:10,d}   {matrix[1, 1]:10,d}")

    print("\nClassification Report:")
    print(report)

    print("Summary metrics:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\n[5/5] Saving model and evaluation results...")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
            "training_years": [2023, 2024],
            "testing_year": 2025,
            "target_meaning": "NASA FIRMS detection recorded in this grid cell on this day",
        },
        MODEL_PATH,
    )

    classifier = model.named_steps["classifier"]
    importance = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": classifier.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importance.to_csv(IMPORTANCE_PATH, index=False)

    metrics_text = (
        "WILDFIRE MODEL EVALUATION\n"
        "=========================\n"
        "Training years: 2023-2024\n"
        "Testing year: 2025\n"
        f"Training rows: {len(X_train)}\n"
        f"Testing rows: {len(X_test)}\n\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Precision: {precision:.4f}\n"
        f"Recall: {recall:.4f}\n"
        f"F1-score: {f1:.4f}\n\n"
        "Confusion matrix (rows=actual, columns=predicted; labels 0,1):\n"
        f"{matrix}\n\n"
        "Classification report:\n"
        f"{report}\n"
        "\nImportant interpretation: target 1 means a NASA FIRMS detection was recorded. "
        "Target 0 means no FIRMS detection was recorded; it does not prove no fire occurred.\n"
        "This evaluation applies to the selected 80 grid cells and the current regional bounding box, "
        "not all of California or locations outside the selected cells.\n"
    )
    METRICS_PATH.write_text(metrics_text, encoding="utf-8")

    print(f"Saved model:       {MODEL_PATH.relative_to(PROJECT_DIR)}")
    print(f"Saved metrics:     {METRICS_PATH.relative_to(PROJECT_DIR)}")
    print(f"Saved importance:  {IMPORTANCE_PATH.relative_to(PROJECT_DIR)}")
    print("\nTraining and evaluation completed successfully.")
    print("Note: these are FIRMS detection estimates, not guaranteed real-world fire probabilities.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nTraining cancelled by user.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
