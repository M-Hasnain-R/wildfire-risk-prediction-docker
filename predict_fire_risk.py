"""Estimate next-days FIRMS detection likelihood for a supported grid cell.

Run from the project root:
    python predict_fire_risk.py

The program only accepts one of the 80 grid cells used during model training.
It fetches an hourly Open-Meteo forecast, aggregates the selected local day into
features matching the training dataset, and runs the saved Random Forest model.

Important: the score estimates a NASA FIRMS detection label for a grid-cell/day.
It is not a calibrated probability of a real wildfire and is not an emergency
warning. A target of 0 in the training data meant no FIRMS detection was recorded.
"""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import requests


PROJECT_DIR = Path(__file__).resolve().parent
GRID_FILE = PROJECT_DIR / "data" / "processed" / "selected_grid_cells.csv"
MODEL_FILE = PROJECT_DIR / "models" / "wildfire_risk_model.joblib"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "America/Los_Angeles"
FORECAST_DAYS = 8  # today plus the next 7 calendar days

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
]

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


def load_locations() -> pd.DataFrame:
    if not GRID_FILE.exists():
        raise FileNotFoundError(
            f"Selected grid file not found: {GRID_FILE.relative_to(PROJECT_DIR)}\n"
            "Run the weather data collection step first."
        )

    cells = pd.read_csv(GRID_FILE)
    required = {"grid_id", "grid_lat", "grid_lon"}
    missing = required.difference(cells.columns)
    if missing:
        raise ValueError(f"Grid file is missing columns: {sorted(missing)}")

    cells = cells.drop_duplicates("grid_id").reset_index(drop=True)
    if cells.empty:
        raise ValueError("No supported grid locations were found.")
    return cells


def select_location(cells: pd.DataFrame) -> pd.Series:
    print("\nSUPPORTED GRID LOCATIONS")
    print("Select one of the locations used during model training.\n")
    for index, cell in cells.iterrows():
        count = cell.get("fire_detections_2023_2024", None)
        count_text = f" | historical detections: {int(count):,}" if pd.notna(count) else ""
        print(
            f"{index + 1:>2}. {cell['grid_id']} "
            f"(lat {float(cell['grid_lat']):.2f}, lon {float(cell['grid_lon']):.2f})"
            f"{count_text}"
        )

    while True:
        answer = input(f"\nEnter location number (1-{len(cells)}): ").strip()
        try:
            selected_index = int(answer) - 1
        except ValueError:
            print("Please enter a whole number from the list.")
            continue
        if 0 <= selected_index < len(cells):
            return cells.iloc[selected_index]
        print(f"Number must be between 1 and {len(cells)}.")


def select_future_date() -> date:
    local_today = datetime.now(ZoneInfo(TIMEZONE)).date()
    first_allowed = local_today + timedelta(days=1)
    last_allowed = local_today + timedelta(days=7)

    print("\nFUTURE DATE")
    print(f"Enter a date from {first_allowed.isoformat()} to {last_allowed.isoformat()}.")

    while True:
        answer = input("Enter date (YYYY-MM-DD): ").strip()
        try:
            selected = date.fromisoformat(answer)
        except ValueError:
            print("Invalid date. Use YYYY-MM-DD, for example 2026-12-23.")
            continue
        if first_allowed <= selected <= last_allowed:
            return selected
        print(f"Date must be between {first_allowed} and {last_allowed} (California local date).")


def fetch_forecast(latitude: float, longitude: float, selected_date: date) -> dict[str, float]:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(HOURLY_VARIABLES),
        "forecast_days": FORECAST_DAYS,
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }

    print("\nRequesting weather forecast from Open-Meteo...")
    try:
        response = requests.get(FORECAST_URL, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not retrieve the weather forecast: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError("Open-Meteo returned a response that was not valid JSON.") from exc

    if payload.get("error"):
        raise RuntimeError(payload.get("reason", "Open-Meteo reported an API error."))

    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        raise RuntimeError("The forecast response did not contain hourly timestamps.")

    hourly_df = pd.DataFrame({"time": times})
    for variable in HOURLY_VARIABLES:
        values = hourly.get(variable)
        if values is None or len(values) != len(times):
            raise RuntimeError(f"Forecast response is missing a complete '{variable}' series.")
        hourly_df[variable] = pd.to_numeric(pd.Series(values), errors="coerce")

    parsed_times = pd.to_datetime(hourly_df["time"], errors="coerce")
    day_mask = parsed_times.dt.date == selected_date
    day_df = hourly_df.loc[day_mask].copy()

    if day_df.empty:
        raise RuntimeError(
            f"No hourly forecast was returned for {selected_date}. "
            "Try a date closer to today."
        )

    # Full local days normally contain 24 hours; daylight-saving transitions
    # can produce 23 or 25. Require at least 20 usable records for a daily mean.
    if len(day_df) < 20:
        raise RuntimeError(
            f"Only {len(day_df)} hourly forecast records were returned for {selected_date}; "
            "a reliable daily aggregate cannot be calculated."
        )

    missing_counts = day_df[HOURLY_VARIABLES].isna().sum()
    if missing_counts.any():
        bad = ", ".join(f"{name}: {count}" for name, count in missing_counts.items() if count)
        raise RuntimeError(f"Some forecast values are missing for the selected date ({bad}).")

    features = {
        "temperature_2m_mean": float(day_df["temperature_2m"].mean()),
        "temperature_2m_max": float(day_df["temperature_2m"].max()),
        "relative_humidity_2m_mean": float(day_df["relative_humidity_2m"].mean()),
        "wind_speed_10m_mean": float(day_df["wind_speed_10m"].mean()),
        "wind_speed_10m_max": float(day_df["wind_speed_10m"].max()),
        "precipitation_sum": float(day_df["precipitation"].sum()),
    }
    return features


def load_model_bundle() -> dict:
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_FILE.relative_to(PROJECT_DIR)}\n"
            "Run train_model.py first."
        )
    print("\nLoading trained model (the model file is large, so this may take a moment)...")
    bundle = joblib.load(MODEL_FILE)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("The saved model file does not contain the expected model bundle.")

    saved_features = bundle.get("feature_columns")
    if saved_features != FEATURE_COLUMNS:
        raise ValueError(
            "The feature columns in the saved model do not match this prediction script. "
            "Please check train_model.py and retrain the model if it has changed."
        )
    return bundle


def main() -> int:
    print("=" * 72)
    print("WILDFIRE RISK PREDICTION — COMMAND LINE TEST")
    print("=" * 72)
    print("This is an educational estimate of a NASA FIRMS detection label, not an emergency warning.")

    cells = load_locations()
    selected_cell = select_location(cells)
    selected_date = select_future_date()

    latitude = float(selected_cell["grid_lat"])
    longitude = float(selected_cell["grid_lon"])
    grid_id = str(selected_cell["grid_id"])

    weather = fetch_forecast(latitude, longitude, selected_date)
    print("Weather forecast received successfully.")

    bundle = load_model_bundle()
    input_values = {
        "grid_lat": latitude,
        "grid_lon": longitude,
        **weather,
        "month": selected_date.month,
        "day_of_year": selected_date.timetuple().tm_yday,
    }
    input_df = pd.DataFrame([input_values], columns=FEATURE_COLUMNS)

    model = bundle["model"]
    predicted_class = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    class_labels = list(model.classes_)
    if 1 not in class_labels:
        raise RuntimeError("The trained model does not contain class 1 (FIRMS detection).")
    detection_score = float(probabilities[class_labels.index(1)])

    print("\n" + "=" * 72)
    print("PREDICTION RESULT")
    print("=" * 72)
    print(f"Date (California local): {selected_date.isoformat()}")
    print(f"Selected grid:            {grid_id}")
    print(f"Coordinates:              {latitude:.2f}, {longitude:.2f}")

    print("\nFORECAST WEATHER")
    print(f"Mean temperature:         {weather['temperature_2m_mean']:.1f} °C")
    print(f"Maximum temperature:      {weather['temperature_2m_max']:.1f} °C")
    print(f"Mean relative humidity:   {weather['relative_humidity_2m_mean']:.1f} %")
    print(f"Mean wind speed:          {weather['wind_speed_10m_mean']:.1f} km/h")
    print(f"Maximum wind speed:       {weather['wind_speed_10m_max']:.1f} km/h")
    print(f"Precipitation:            {weather['precipitation_sum']:.1f} mm")

    print("\nMODEL OUTPUT")
    print("Predicted class:", "FIRMS detection (1)" if predicted_class == 1 else "No FIRMS detection (0)")
    print(f"Model-estimated FIRMS-detection score: {detection_score * 100:.1f}%")
    print("\nIMPORTANT INTERPRETATION")
    print("This score is not a calibrated probability of a real wildfire.")
    print("Class 0 means the model predicts no FIRMS detection for this grid-cell/day;")
    print("it does not prove that no fire will occur. Do not use this as an emergency warning.")
    print("The estimate applies only to the selected training grid cells and study region.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nPrediction cancelled.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
