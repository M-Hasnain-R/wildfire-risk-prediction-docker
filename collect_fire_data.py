"""Download 2023-2025 NASA FIRMS VIIRS fire detections for the California bbox.

Run from the project root:
    python collect_fire_data.py

The script uses the existing .env file and writes raw CSV data to data/raw/.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from dotenv import load_dotenv


BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
START_DATE = date(2023, 1, 1)
END_DATE = date(2025, 12, 31)
MAX_DAYS_PER_REQUEST = 5
OUTPUT_FILE = Path("data/raw/nasa_firms_california_2023_2025.csv")
REQUIRED_COLUMNS = {"latitude", "longitude", "acq_date", "frp"}


def required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Missing {name} in the project .env file.")
    return value


def build_url(map_key: str, source: str, bbox: str, days: int, start: date) -> str:
    safe_key = quote(map_key, safe="")
    safe_source = quote(source, safe="_")
    safe_bbox = quote(bbox, safe=",.-")
    return (
        f"{BASE_URL}/{safe_key}/{safe_source}/{safe_bbox}/"
        f"{days}/{start.isoformat()}"
    )


def download_batch(
    session: requests.Session,
    map_key: str,
    source: str,
    bbox: str,
    days: int,
    batch_start: date,
) -> pd.DataFrame:
    url = build_url(map_key, source, bbox, days, batch_start)
    last_error: Exception | None = None

    for attempt in range(1, 4):
        try:
            response = session.get(url, timeout=120)
            response.raise_for_status()
            content = response.text.strip()

            if not content:
                raise RuntimeError("NASA returned an empty response.")

            frame = pd.read_csv(StringIO(content))
            missing = REQUIRED_COLUMNS.difference(frame.columns)
            if missing:
                preview = content[:250].replace("\n", " ")
                raise RuntimeError(
                    "NASA response is not the expected FIRMS CSV. "
                    f"Missing columns: {sorted(missing)}. Preview: {preview}"
                )
            return frame

        except (requests.RequestException, pd.errors.ParserError, RuntimeError) as exc:
            last_error = exc
            if attempt < 3:
                wait_seconds = attempt * 3
                print(f"  Request attempt {attempt} failed; retrying in {wait_seconds}s...")
                time.sleep(wait_seconds)

    raise RuntimeError(f"Could not download batch starting {batch_start}: {last_error}")


def main() -> int:
    load_dotenv()

    try:
        map_key = required_env("FIRMS_MAP_KEY")
        source = os.getenv("FIRMS_SOURCE", "VIIRS_SNPP_SP").strip()
        bbox = required_env("CALIFORNIA_BBOX")

        if map_key == "PASTE_YOUR_NASA_MAP_KEY_HERE":
            raise ValueError("FIRMS_MAP_KEY is still a placeholder in .env.")

        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        if OUTPUT_FILE.exists():
            OUTPUT_FILE.unlink()

        total_days = (END_DATE - START_DATE).days + 1
        total_batches = (total_days + MAX_DAYS_PER_REQUEST - 1) // MAX_DAYS_PER_REQUEST

        print("NASA FIRMS historical data collection")
        print(f"Source: {source}")
        print(f"Date range: {START_DATE} to {END_DATE}")
        print(f"California bounding box: {bbox}")
        print(f"Requests planned: {total_batches} (maximum {MAX_DAYS_PER_REQUEST} days each)")
        print("Output: data/raw/nasa_firms_california_2023_2025.csv")
        print("\nStarting download...\n")

        session = requests.Session()
        current_date = START_DATE
        batch_number = 0
        total_rows = 0
        file_has_header = False

        while current_date <= END_DATE:
            batch_number += 1
            days = min(MAX_DAYS_PER_REQUEST, (END_DATE - current_date).days + 1)
            batch_end = current_date + timedelta(days=days - 1)

            frame = download_batch(
                session=session,
                map_key=map_key,
                source=source,
                bbox=bbox,
                days=days,
                batch_start=current_date,
            )

            # Keep the NASA response raw; cleaning and geographic filtering come later.
            frame.to_csv(
                OUTPUT_FILE,
                mode="a",
                index=False,
                header=not file_has_header,
            )
            file_has_header = True
            total_rows += len(frame)

            print(
                f"[{batch_number}/{total_batches}] "
                f"{current_date} to {batch_end}: {len(frame):,} records "
                f"(total: {total_rows:,})"
            )

            current_date += timedelta(days=days)
            # Keep requests sequential and avoid unnecessary pressure on the service.
            time.sleep(0.25)

        print("\nDATA COLLECTION COMPLETED")
        print(f"Total records downloaded: {total_rows:,}")
        print(f"Saved file: {OUTPUT_FILE.resolve()}")
        print("Note: the bounding box can include areas outside California; ")
        print("an exact California boundary filter will be applied in a later step.")
        return 0

    except (ValueError, RuntimeError, requests.RequestException) as exc:
        print(f"\nDATA COLLECTION FAILED: {exc}")
        print("Any completed batches remain saved in the output CSV.")
        return 1
    except KeyboardInterrupt:
        print("\nDownload stopped by user. Completed batches remain in the output CSV.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
