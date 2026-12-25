"""Train, tune, and evaluate the wildfire FIRMS-detection classifier.

This script intentionally keeps two independent evaluations:
1. A reproducible, stratified random holdout from the 2023-2024 development data
   for the course rubric (train_test_split with random_state and stratify).
2. A chronological 2025 holdout, never used during model selection, to measure
   performance on a later year for the project's future-prediction use case.

The target is a NASA FIRMS detection label for a grid-cell/day, not confirmed
proof that a real wildfire did or did not occur.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.base import clone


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
RANDOM_STATE = 42
INTERNAL_TEST_SIZE = 0.20
N_SPLITS = 5
SCORING = "f1"  # F1 for positive class 1 (FIRMS detection)

# 2 * 2 * 2 = 8 parameter combinations; 8 * 5 = 40 CV fits, plus one refit.
PARAM_GRID = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [12, 18],
}


def evaluate_classifier(
    y_true: pd.Series,
    y_pred: Any,
    title: str,
) -> dict[str, Any]:
    """Calculate and print standard binary-classification metrics."""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["No FIRMS detection (0)", "FIRMS detection (1)"],
        zero_division=0,
    )

    print(f"\n{title}")
    print("-" * len(title))
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("Confusion matrix (rows=actual, columns=predicted; labels 0,1):")
    print(matrix)
    print("Classification report:")
    print(report)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matrix": matrix,
        "report": report,
    }


def make_pipeline() -> Pipeline:
    """Build a single preprocessing + estimator Pipeline.

    Every feature in this dataset is numeric. ColumnTransformer routes all
    selected numeric columns through a median imputer. Because it is inside
    the Pipeline, each CV fold learns imputation medians from that fold's
    training partition only, preventing preprocessing leakage.
    """
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    preprocessor = ColumnTransformer(
        transformers=[("numeric", numeric_pipeline, FEATURE_COLUMNS)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    classifier = RandomForestClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = ["date", TARGET_COLUMN, *FEATURE_COLUMNS]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        raise ValueError("Some date values could not be parsed.")

    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("The target contains missing or non-numeric values.")
    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("The target must contain only binary values 0 and 1.")

    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["year"] = df["date"].dt.year
    required_years = {2023, 2024, 2025}
    found_years = set(df["year"].unique())
    if not required_years.issubset(found_years):
        raise ValueError(
            f"Expected records from 2023, 2024 and 2025; found {sorted(found_years)}."
        )
    return df


def main() -> int:
    print("=" * 76)
    print("WILDFIRE FIRMS-DETECTION MODEL — PIPELINE + GRIDSEARCHCV")
    print("=" * 76)

    if not DATA_PATH.exists():
        print(f"ERROR: Dataset not found: {DATA_PATH}")
        return 1

    print(f"\n[1/7] Loading dataset: {DATA_PATH.relative_to(PROJECT_DIR)}")
    df = validate_dataset(pd.read_csv(DATA_PATH))
    print(f"Total rows: {len(df):,}")
    print(f"Target distribution: {df[TARGET_COLUMN].value_counts().sort_index().to_dict()}")

    # Keep 2025 completely separate before any fitting or hyperparameter search.
    # This is the chronological test set used for the future-year evaluation.
    development_df = df[df["year"].isin([2023, 2024])].copy()
    future_test_df = df[df["year"] == 2025].copy()
    X_development = development_df[FEATURE_COLUMNS]
    y_development = development_df[TARGET_COLUMN].astype(int)
    X_future_test = future_test_df[FEATURE_COLUMNS]
    y_future_test = future_test_df[TARGET_COLUMN].astype(int)

    if y_development.nunique() != 2 or y_future_test.nunique() != 2:
        raise ValueError("Both classes 0 and 1 must exist in development and 2025 data.")

    print("\n[2/7] Splitting development data before preprocessing/model fitting...")
    # Rubric requirement: reproducible stratified holdout. This split is made
    # before the Pipeline is fitted, so the holdout cannot influence preprocessing.
    X_train, X_test, y_train, y_test = train_test_split(
        X_development,
        y_development,
        test_size=INTERNAL_TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_development,
    )
    print("Development years: 2023-2024")
    print(f"X_train rows: {len(X_train):,}")
    print(f"X_test rows:  {len(X_test):,} (stratified internal holdout)")
    print(f"2025 chronological test rows: {len(X_future_test):,}")
    print("random_state:", RANDOM_STATE)
    print("stratify:", TARGET_COLUMN)
    print("Training class distribution:", y_train.value_counts().sort_index().to_dict())
    print("Internal test class distribution:", y_test.value_counts().sort_index().to_dict())

    print("\n[3/7] Calculating majority-class baseline...")
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_internal_pred = baseline.predict(X_test)
    baseline_future = DummyClassifier(strategy="most_frequent")
    baseline_future.fit(X_development, y_development)
    baseline_future_pred = baseline_future.predict(X_future_test)
    baseline_internal = evaluate_classifier(
        y_test, baseline_internal_pred, "BASELINE — STRATIFIED INTERNAL HOLDOUT"
    )
    baseline_future_metrics = evaluate_classifier(
        y_future_test, baseline_future_pred, "BASELINE — 2025 CHRONOLOGICAL HOLDOUT"
    )

    print("\n[4/7] Building the preprocessing + model Pipeline...")
    pipeline = make_pipeline()
    print("Pipeline steps:", list(pipeline.named_steps.keys()))
    print("ColumnTransformer numeric columns:", FEATURE_COLUMNS)
    print("Preprocessing: SimpleImputer(strategy='median')")
    print("Classifier: RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=1)")

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    candidate_count = math.prod(len(values) for values in PARAM_GRID.values())
    cv_fit_count = candidate_count * N_SPLITS
    total_search_fits = cv_fit_count + 1  # GridSearchCV refits best estimator once.

    print("\n[5/7] Running GridSearchCV...")
    print("Parameter grid:")
    for parameter, values in PARAM_GRID.items():
        print(f"  {parameter}: {values}")
    print(f"CV folds: {N_SPLITS}")
    print(f"Scoring: {SCORING}")
    print(f"Candidate combinations: {candidate_count}")
    print(f"Total fits: {cv_fit_count} CV fits + 1 best-estimator refit = {total_search_fits}")

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAM_GRID,
        scoring=SCORING,
        cv=cv,
        refit=True,
        n_jobs=1,
        return_train_score=True,
        verbose=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)

    print("\nGridSearchCV completed.")
    print("Best parameters:")
    for name, value in search.best_params_.items():
        print(f"  {name}: {value}")
    print(f"Best mean CV F1-score: {search.best_score_:.4f}")

    print("\n[6/7] Evaluating tuned model on held-out data...")
    tuned_internal_pred = search.best_estimator_.predict(X_test)
    tuned_internal = evaluate_classifier(
        y_test, tuned_internal_pred, "TUNED PIPELINE — STRATIFIED INTERNAL HOLDOUT"
    )

    # The random internal test set above checks the rubric workflow. For the
    # project's forward-in-time goal, refit the selected settings on all of
    # 2023-2024 and evaluate once on the untouched 2025 chronological holdout.
    final_model = clone(search.best_estimator_)
    final_model.fit(X_development, y_development)
    future_pred = final_model.predict(X_future_test)
    future_metrics = evaluate_classifier(
        y_future_test, future_pred, "FINAL PIPELINE — 2025 CHRONOLOGICAL HOLDOUT"
    )

    print("\nCV vs holdout comparison:")
    print(f"Best mean CV F1:                  {search.best_score_:.4f}")
    print(f"Stratified internal holdout F1:   {tuned_internal['f1']:.4f}")
    print(f"2025 chronological holdout F1:    {future_metrics['f1']:.4f}")
    print("Interpret score gaps with care: the 2025 result measures a later year;")
    print("the random split/CV results are within the 2023-2024 development period.")

    print("\n[7/7] Saving final Pipeline, evaluation report, and feature importance...")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
            "training_years": [2023, 2024],
            "testing_year": 2025,
            "target_meaning": "NASA FIRMS detection recorded in this grid cell on this day",
            "best_params": search.best_params_,
            "best_cv_f1": float(search.best_score_),
            "cv_folds": N_SPLITS,
            "scoring": SCORING,
            "random_state": RANDOM_STATE,
        },
        MODEL_PATH,
        compress=3,
    )

    classifier = final_model.named_steps["classifier"]
    importance = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": classifier.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importance.to_csv(IMPORTANCE_PATH, index=False)

    metrics_text = [
        "WILDFIRE FIRMS-DETECTION MODEL EVALUATION",
        "========================================",
        "Target: fire_detected (1 = FIRMS detection recorded; 0 = no FIRMS detection recorded)",
        "Task: binary classification",
        f"Overall class distribution: {df[TARGET_COLUMN].value_counts().sort_index().to_dict()}",
        "",
        "DATA SPLITS",
        "-----------",
        "Development data: 2023-2024",
        f"Stratified train_test_split: test_size={INTERNAL_TEST_SIZE}, random_state={RANDOM_STATE}, stratify=y",
        f"Internal training rows: {len(X_train)}",
        f"Internal holdout rows: {len(X_test)}",
        "Chronological future test: 2025 (kept separate before model fitting/search)",
        f"2025 rows: {len(X_future_test)}",
        "",
        "BASELINE",
        "--------",
        "DummyClassifier(strategy='most_frequent')",
        f"Internal holdout accuracy: {baseline_internal['accuracy']:.4f}",
        f"Internal holdout F1: {baseline_internal['f1']:.4f}",
        f"2025 holdout accuracy: {baseline_future_metrics['accuracy']:.4f}",
        f"2025 holdout F1: {baseline_future_metrics['f1']:.4f}",
        "",
        "PREPROCESSING PIPELINE",
        "----------------------",
        "ColumnTransformer: numeric columns -> SimpleImputer(strategy='median')",
        "Final estimator: RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=1)",
        "Preprocessing is fitted inside each CV training fold through the Pipeline.",
        "",
        "GRIDSEARCHCV",
        "------------",
        f"Parameter grid: {PARAM_GRID}",
        f"CV: StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={RANDOM_STATE})",
        f"Scoring: {SCORING}",
        f"Candidates: {candidate_count}",
        f"Fits: {cv_fit_count} CV fits + 1 refit = {total_search_fits}",
        f"Best parameters: {search.best_params_}",
        f"Best mean CV F1: {search.best_score_:.4f}",
        "",
        "TUNED PIPELINE — STRATIFIED INTERNAL HOLDOUT (2023-2024)",
        "--------------------------------------------------------",
        f"Accuracy: {tuned_internal['accuracy']:.4f}",
        f"Precision: {tuned_internal['precision']:.4f}",
        f"Recall: {tuned_internal['recall']:.4f}",
        f"F1-score: {tuned_internal['f1']:.4f}",
        "Confusion matrix (rows=actual, columns=predicted; labels 0,1):",
        str(tuned_internal["matrix"]),
        "Classification report:",
        tuned_internal["report"],
        "",
        "FINAL PIPELINE — CHRONOLOGICAL 2025 HOLDOUT",
        "--------------------------------------------",
        f"Accuracy: {future_metrics['accuracy']:.4f}",
        f"Precision: {future_metrics['precision']:.4f}",
        f"Recall: {future_metrics['recall']:.4f}",
        f"F1-score: {future_metrics['f1']:.4f}",
        "Confusion matrix (rows=actual, columns=predicted; labels 0,1):",
        str(future_metrics["matrix"]),
        "Classification report:",
        future_metrics["report"],
        "",
        "INTERPRETATION",
        "--------------",
        f"Best CV F1: {search.best_score_:.4f}; internal holdout F1: {tuned_internal['f1']:.4f}; 2025 F1: {future_metrics['f1']:.4f}.",
        "The internal holdout and CV are from 2023-2024; 2025 is a separate later-year evaluation.",
        "The 2025 holdout is the more relevant check for forward-in-time generalization.",
        "Target 1 means a NASA FIRMS detection was recorded. Target 0 means no FIRMS detection was recorded; it does not prove no fire occurred.",
        "This evaluation applies only to the selected 80 grid cells and current regional bounding box, not all of California or arbitrary locations.",
        "predict_proba() is a model score for the FIRMS-detection label, not a calibrated probability of a real wildfire.",
        "Do not use this educational prototype for emergency or safety decisions.",
    ]
    METRICS_PATH.write_text("\n".join(metrics_text) + "\n", encoding="utf-8")

    print(f"\nSaved model:      {MODEL_PATH.relative_to(PROJECT_DIR)}")
    print(f"Saved metrics:    {METRICS_PATH.relative_to(PROJECT_DIR)}")
    print(f"Saved importance: {IMPORTANCE_PATH.relative_to(PROJECT_DIR)}")
    print("\nTraining, search, evaluation and saving completed successfully.")
    print("Final saved estimator is a complete preprocessing + classifier Pipeline.")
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
