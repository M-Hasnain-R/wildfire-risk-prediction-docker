"""Small connection test for NASA FIRMS and Open-Meteo.

Run this before downloading the full 2023-2025 dataset.
"""

from __future__ import annotations

import os
import sys
from io import StringIO
from urllib.parse import quote

import pandas as pd
import requests
from dotenv import load_dotenv


FIRMS_AREA_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
OPEN_METEO_HISTORICAL_FORECAST_URL = (
    "https://historical-forecast-api.open-meteo.com/v1/forecast"
)


def get_required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Missing {name}. Add it to your local .env file.")
    return value


def test_nasa_firms() -> bool:
    print("\n[1/2] Testing NASA FIRMS...")

    map_key = get_required_env("FIRMS_MAP_KEY")
    if map_key == "PASTE_YOUR_NASA_MAP_KEY_HERE":
        raise ValueError(
            "FIRMS_MAP_KEY is still a placeholder. Add your real key to .env."
        )

    source = os.getenv("FIRMS_SOURCE", "VIIRS_SNPP_SP").strip()
    bbox = get_required_env("CALIFORNIA_BBOX")
    test_date = get_required_env("TEST_DATE")

    # NASA expects the bounding box in west,south,east,north order.
    encoded_bbox = quote(bbox, safe=",.-")
    url = (
        f"{FIRMS_AREA_URL}/{map_key}/{source}/"
        f"{encoded_bbox}/1/{test_date}"
    )

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    body = response.text.strip()
    if not body:
        raise RuntimeError("NASA FIRMS returned an empty response.")

    # FIRMS returns CSV. Parse it so we can confirm the expected columns.
    try:
        fire_df = pd.read_csv(StringIO(body))
    except Exception as exc:
        raise RuntimeError(
            "NASA FIRMS did not return readable CSV. Check the MAP_KEY, "
            f"sensor and date. Response preview: {body[:300]}"
        ) from exc

    expected_columns = {"latitude", "longitude", "acq_date", "frp"}
    missing = expected_columns.difference(fire_df.columns)
    if missing:
        raise RuntimeError(
            "NASA response is missing expected columns: "
            f"{', '.join(sorted(missing))}. Response preview: {body[:300]}"
        )

    print("NASA FIRMS connection: SUCCESS")
    print(f"Sensor: {source}")
    print(f"Test date: {test_date}")
    print(f"Rows returned: {len(fire_df):,}")
    print(f"Columns: {', '.join(fire_df.columns.astype(str))}")

    if fire_df.empty:
        print("No detections were returned for this test day and area.")
        print("The API connection still worked; this is not an API error.")
    else:
        print("\nFirst 5 fire detections:")
        print(fire_df.head().to_string(index=False))

    return True


def test_open_meteo() -> bool:
    print("\n[2/2] Testing Open-Meteo Historical Forecast API...")

    latitude = float(get_required_env("TEST_LATITUDE"))
    longitude = float(get_required_env("TEST_LONGITUDE"))
    test_date = get_required_env("TEST_DATE")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": test_date,
        "end_date": test_date,
        "hourly": (
            "temperature_2m,relative_humidity_2m,"
            "wind_speed_10m,precipitation"
        ),
        "timezone": "America/Los_Angeles",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }

    response = requests.get(
        OPEN_METEO_HISTORICAL_FORECAST_URL,
        params=params,
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()

    if "hourly" not in payload or "time" not in payload["hourly"]:
        raise RuntimeError(
            "Open-Meteo response did not contain hourly weather data: "
            f"{payload}"
        )

    weather_df = pd.DataFrame(payload["hourly"])
    if weather_df.empty:
        raise RuntimeError("Open-Meteo returned no hourly weather rows.")

    print("Open-Meteo connection: SUCCESS")
    print(f"Coordinates: {latitude}, {longitude}")
    print(f"Test date: {test_date}")
    print(f"Hourly rows returned: {len(weather_df):,}")
    print(f"Units: {payload.get('hourly_units', {})}")
    print("\nFirst 5 hourly weather records:")
    print(weather_df.head().to_string(index=False))

    return True


def main() -> int:
    load_dotenv()

    try:
        firms_ok = test_nasa_firms()
        weather_ok = test_open_meteo()
    except (ValueError, requests.RequestException, RuntimeError, KeyError) as exc:
        print(f"\nTEST FAILED: {exc}")
        return 1

    if firms_ok and weather_ok:
        print("\nBoth API connection tests passed.")
        print("Next: build the historical data-collection pipeline.")
        return 0

    print("\nOne or more API tests did not pass.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
