"""Build a daily fire-and-weather dataset for the California study region.

Run from the project root:
    python collect_weather_data.py

Inputs:
    data/raw/nasa_firms_california_2023_2025.csv

Outputs:
    data/raw/open_meteo_historical_forecast_2023_2025.csv
    data/processed/selected_grid_cells.csv
    data/processed/fire_weather_dataset_2023_2025.csv

Open-Meteo is a public API and does not require an API key for non-commercial use.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests


# ---------------------------- Project settings ---------------------------- #
START_DATE = "2023-01-01"
END_DATE = "2025-12-31"
GRID_SIZE_DEGREES = 0.5
MAX_GRID_CELLS = 80
LOCATIONS_PER_REQUEST = 20
REQUEST_DELAY_SECONDS = 1.0

NASA_FILE = Path("data/raw/nasa_firms_california_2023_2025.csv")
WEATHER_RAW_FILE = Path("data/raw/open_meteo_historical_forecast_2023_2025.csv")
GRID_FILE = Path("data/processed/selected_grid_cells.csv")
TRAINING_FILE = Path("data/processed/fire_weather_dataset_2023_2025.csv")

WEATHER_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
DAILY_VARIABLES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "precipitation_sum",
]

REQUIRED_FIRE_COLUMNS = {"latitude", "longitude", "acq_date", "acq_time", "frp"}


def grid_id_for(latitude: float, longitude: float) -> str:
    """Create a stable ID for a 0.5-degree representative grid location."""
    return f"lat_{latitude:.2f}_lon_{longitude:.2f}"


def prepare_fire_cells(fires: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign detections to grid points and choose cells using 2023-2024 data.

    Cell selection uses only 2023-2024 detections. 2025 is left untouched for
    later chronological model evaluation.
    """
    missing = REQUIRED_FIRE_COLUMNS.difference(fires.columns)
    if missing:
        raise ValueError(f"NASA CSV is missing required columns: {sorted(missing)}")

    fires = fires.copy()
    fires["latitude"] = pd.to_numeric(fires["latitude"], errors="coerce")
    fires["longitude"] = pd.to_numeric(fires["longitude"], errors="coerce")
    fires["frp"] = pd.to_numeric(fires["frp"], errors="coerce")
    fires["acq_time"] = pd.to_numeric(fires["acq_time"], errors="coerce")

    # NASA FIRMS acquisition times are UTC. Convert them to California local
    # calendar dates so the fire labels align with Open-Meteo's local daily data.
    acq_time_text = fires["acq_time"].astype("Int64").astype("string").str.zfill(4)
    acq_datetime_utc = pd.to_datetime(
        fires["acq_date"].astype("string") + " " + acq_time_text,
        format="%Y-%m-%d %H%M",
        errors="coerce",
        utc=True,
    )
    fires["local_date"] = (
        acq_datetime_utc.dt.tz_convert("America/Los_Angeles").dt.strftime("%Y-%m-%d")
    )
    fires = fires.dropna(subset=["latitude", "longitude", "local_date"])
    fires = fires[fires["local_date"].between(START_DATE, END_DATE)].copy()

    # Keep the same California study-area bounding box used for the NASA query.
    # It is a rectangular study area and may include small neighboring areas.
    fires = fires[
        fires["latitude"].between(32.5, 42.1)
        & fires["longitude"].between(-124.5, -114.1)
    ].copy()

    if fires.empty:
        raise ValueError("No NASA detections remain inside the configured study-area bounding box.")

    fires["grid_lat"] = (fires["latitude"] / GRID_SIZE_DEGREES).round() * GRID_SIZE_DEGREES
    fires["grid_lon"] = (fires["longitude"] / GRID_SIZE_DEGREES).round() * GRID_SIZE_DEGREES
    fires["grid_id"] = [
        grid_id_for(lat, lon) for lat, lon in zip(fires["grid_lat"], fires["grid_lon"])
    ]

    selection_data = fires[fires["local_date"] < "2025-01-01"]
    cell_counts = (
        selection_data.groupby(["grid_id", "grid_lat", "grid_lon"], as_index=False)
        .size()
        .rename(columns={"size": "fire_detections_2023_2024"})
        .sort_values("fire_detections_2023_2024", ascending=False)
        .head(MAX_GRID_CELLS)
        .reset_index(drop=True)
    )

    if cell_counts.empty:
        raise ValueError("Could not select any grid cells from 2023-2024 NASA records.")

    selected_ids = set(cell_counts["grid_id"])
    fires = fires[fires["grid_id"].isin(selected_ids)].copy()
    return fires, cell_counts


def request_weather_batch(
    session: requests.Session,
    cells: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Fetch all daily weather variables for one batch of grid locations."""
    latitudes = ",".join(f"{value:.2f}" for value in cells["grid_lat"].tolist())
    longitudes = ",".join(f"{value:.2f}" for value in cells["grid_lon"].tolist())

    params = {
        "latitude": latitudes,
        "longitude": longitudes,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "America/Los_Angeles",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }

    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = session.get(WEATHER_URL, params=params, timeout=180)
            response.raise_for_status()
            payload = response.json()

            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(payload.get("reason", "Open-Meteo returned an API error."))

            results = payload if isinstance(payload, list) else [payload]
            if len(results) != len(cells):
                raise RuntimeError(
                    f"Open-Meteo returned {len(results)} locations for {len(cells)} requested cells."
                )

            batch_rows: list[dict[str, Any]] = []
            for (_, cell), result in zip(cells.iterrows(), results):
                if result.get("error"):
                    raise RuntimeError(result.get("reason", "One location returned an API error."))

                daily = result.get("daily") or {}
                dates = daily.get("time") or []
                if not dates:
                    raise RuntimeError("Open-Meteo response did not contain daily dates.")

                values = {name: daily.get(name, []) for name in DAILY_VARIABLES}
                for variable, series in values.items():
                    if len(series) != len(dates):
                        raise RuntimeError(
                            f"Weather variable '{variable}' has {len(series)} values for {len(dates)} dates."
                        )

                for index, day in enumerate(dates):
                    row: dict[str, Any] = {
                        "grid_id": cell["grid_id"],
                        "grid_lat": float(cell["grid_lat"]),
                        "grid_lon": float(cell["grid_lon"]),
                        "date": day,
                    }
                    for variable, series in values.items():
                        row[variable] = series[index]
                    batch_rows.append(row)

            return batch_rows

        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_error = exc
            if attempt < 3:
                wait_seconds = attempt * 5
                print(f"  Attempt {attempt} failed: {exc}")
                print(f"  Retrying in {wait_seconds} seconds...")
                time.sleep(wait_seconds)

    raise RuntimeError(f"Weather batch failed after 3 attempts: {last_error}")


def build_training_dataset(
    weather: pd.DataFrame,
    fires: pd.DataFrame,
) -> pd.DataFrame:
    """Create one row per selected grid cell and date, including no-fire days."""
    fire_daily = (
        fires.groupby(["grid_id", "local_date"], as_index=False)
        .agg(
            fire_detections=("frp", "size"),
            frp_sum=("frp", "sum"),
            frp_max=("frp", "max"),
        )
        .rename(columns={"local_date": "date"})
    )

    dataset = weather.merge(fire_daily, on=["grid_id", "date"], how="left")
    dataset["fire_detections"] = dataset["fire_detections"].fillna(0).astype("int32")
    dataset["frp_sum"] = dataset["frp_sum"].fillna(0.0)
    dataset["frp_max"] = dataset["frp_max"].fillna(0.0)
    dataset["fire_detected"] = (dataset["fire_detections"] > 0).astype("int8")

    dataset["date"] = pd.to_datetime(dataset["date"])
    dataset["month"] = dataset["date"].dt.month.astype("int8")
    dataset["day_of_year"] = dataset["date"].dt.dayofyear.astype("int16")
    dataset = dataset.sort_values(["date", "grid_id"]).reset_index(drop=True)
    return dataset


def main() -> int:
    print("=" * 72)
    print("CALIFORNIA REGION — HISTORICAL WEATHER + FIRE DATASET")
    print("=" * 72)

    if not NASA_FILE.exists():
        print(f"ERROR: NASA CSV not found: {NASA_FILE}")
        print("Run collect_fire_data.py first.")
        return 1

    try:
        print("\n[1/4] Reading NASA FIRMS records...")
        fires_input = pd.read_csv(NASA_FILE)
        print(f"NASA records read: {len(fires_input):,}")
        if "acq_time" not in fires_input.columns:
            raise ValueError(
                "The NASA CSV does not contain 'acq_time'. Re-download the full FIRMS CSV; "
                "this field is needed to align UTC detections with California local dates."
            )
        print("NASA acquisition timestamps will be converted from UTC to California local dates.")

        fires, cells = prepare_fire_cells(fires_input)
        GRID_FILE.parent.mkdir(parents=True, exist_ok=True)
        cells.to_csv(GRID_FILE, index=False)
        print(f"Unique 0.5-degree grid cells in study data: {fires['grid_id'].nunique():,}")
        print(f"Selected grid cells: {len(cells):,} (ranked by 2023-2024 fire detections)")
        print(f"Saved grid list: {GRID_FILE}")

        print("\n[2/4] Requesting Open-Meteo Historical Forecast data...")
        batches = [
            cells.iloc[start : start + LOCATIONS_PER_REQUEST].reset_index(drop=True)
            for start in range(0, len(cells), LOCATIONS_PER_REQUEST)
        ]
        print(f"Locations per request: {LOCATIONS_PER_REQUEST}")
        print(f"Weather requests planned: {len(batches)}")
        print(f"Date range: {START_DATE} to {END_DATE}")
        print("Daily variables: " + ", ".join(DAILY_VARIABLES))

        session = requests.Session()
        weather_rows: list[dict[str, Any]] = []
        for number, batch in enumerate(batches, start=1):
            rows = request_weather_batch(session, batch)
            weather_rows.extend(rows)
            print(
                f"[{number}/{len(batches)}] Received {len(rows):,} daily weather rows "
                f"(total: {len(weather_rows):,})"
            )
            if number < len(batches):
                time.sleep(REQUEST_DELAY_SECONDS)

        weather = pd.DataFrame(weather_rows)
        if weather.empty:
            raise RuntimeError("No weather records were returned by Open-Meteo.")

        WEATHER_RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
        GRID_FILE.parent.mkdir(parents=True, exist_ok=True)
        weather.to_csv(WEATHER_RAW_FILE, index=False)
        print(f"\nSaved raw weather data: {WEATHER_RAW_FILE}")

        print("\n[3/4] Matching fire detections with weather by grid cell and date...")
        dataset = build_training_dataset(weather, fires)
        TRAINING_FILE.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(TRAINING_FILE, index=False)

        positives = int(dataset["fire_detected"].sum())
        negatives = int((dataset["fire_detected"] == 0).sum())
        missing_weather = int(dataset[DAILY_VARIABLES].isna().any(axis=1).sum())

        print("\n[4/4] COLLECTION COMPLETED")
        print(f"Selected grid cells: {dataset['grid_id'].nunique():,}")
        print(f"Training dataset rows: {len(dataset):,}")
        print(f"Fire-detection days (target 1): {positives:,}")
        print(f"No-detection days (target 0): {negatives:,}")
        print(f"Rows with at least one missing weather value: {missing_weather:,}")
        print(f"Saved training dataset: {TRAINING_FILE}")
        print("\nImportant: target 0 means no FIRMS detection was recorded in that grid cell/day;")
        print("it is not proof that no fire occurred. This is a California-region bounding box, not an exact state polygon.")
        print("Next: inspect the dataset, then train and evaluate the classifier using chronological dates.")
        return 0

    except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
        print(f"\nCOLLECTION FAILED: {exc}")
        print("Check the network connection and try again. The NASA raw CSV is unchanged.")
        return 1
    except KeyboardInterrupt:
        print("\nStopped by user. Re-run the script to restart the weather collection.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
