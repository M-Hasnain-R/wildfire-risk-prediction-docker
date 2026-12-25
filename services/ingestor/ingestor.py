from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pika
import psycopg2
import requests
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

LOG = logging.getLogger("wildfire.ingestor")
NASA_AREA_BASE = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
OPEN_METEO_URL = os.getenv("WEATHER_API_URL", "https://api.open-meteo.com/v1/forecast")
QUEUE_NAME = os.getenv("RABBITMQ_QUEUE", "wildfire.batches")
DLX_NAME = os.getenv("RABBITMQ_DLX", "wildfire.batches.dlx")
DLQ_NAME = os.getenv("RABBITMQ_DLQ", "wildfire.batches.dlq")
DLQ_ROUTING_KEY = os.getenv("RABBITMQ_DLQ_ROUTING_KEY", "wildfire.batches.dead")
STAGING_ROOT = Path(os.getenv("STAGING_DIR", "/app/staging"))
INBOX_DIR = Path(os.getenv("INBOX_DIR", str(STAGING_ROOT / "inbox")))
RAW_DIR = STAGING_ROOT / "raw"
PROCESSED_DIR = STAGING_ROOT / "processed"
GRID_FILE = Path(os.getenv("GRID_CSV", "/app/data/processed/selected_grid_cells.csv"))

# Each cron invocation pushes its latest-cycle gauges to Pushgateway.
METRICS_REGISTRY = CollectorRegistry()
CYCLE_SUCCESS = Gauge("ingestor_last_cycle_success", "Whether the last ingestion cycle completed without errors", registry=METRICS_REGISTRY)
CYCLE_TIMESTAMP = Gauge("ingestor_last_cycle_timestamp_seconds", "Unix timestamp of the last ingestion cycle", registry=METRICS_REGISTRY)
CYCLE_DURATION = Gauge("ingestor_last_cycle_duration_seconds", "Duration of the last ingestion cycle", registry=METRICS_REGISTRY)
BATCHES_IN_CYCLE = Gauge("ingestor_batches_registered_in_cycle", "Batches registered in the last cron cycle", ["source"], registry=METRICS_REGISTRY)
RECORDS_IN_CYCLE = Gauge("ingestor_records_collected_in_cycle", "Records collected in the last cron cycle", ["source"], registry=METRICS_REGISTRY)
ERRORS_IN_CYCLE = Gauge("ingestor_errors_in_cycle", "Errors observed in the last cron cycle", registry=METRICS_REGISTRY)
CYCLE_ERROR_COUNT = 0


def required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Required environment variable is missing: {name}")
    return value


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def pg_connect():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "wildfire_db"),
        user=os.getenv("POSTGRES_USER", "wildfire_app"),
        password=required_env("POSTGRES_PASSWORD"),
        connect_timeout=10,
    )


def ensure_schema_compatibility() -> None:
    """Add queue-publish tracking to databases created by the previous stage."""
    with pg_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "ALTER TABLE ingestion_batches "
                "ADD COLUMN IF NOT EXISTS queue_published_at TIMESTAMPTZ"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_ingestion_batches_unpublished "
                "ON ingestion_batches (created_at) "
                "WHERE queue_published_at IS NULL AND status = 'pending'"
            )


def stable_batch_id(source: str, payload: bytes) -> str:
    digest = hashlib.sha256(payload).hexdigest()[:20]
    date_part = utc_now().strftime("%Y%m%d")
    return f"{source}-{date_part}-{digest}"


def write_raw_payload(source: str, batch_id: str, extension: str, payload: bytes) -> Path:
    day_folder = utc_now().strftime("%Y/%m/%d")
    destination_dir = RAW_DIR / day_folder / source
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{batch_id}.{extension}"
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_bytes(payload)
        temporary.replace(destination)
    return destination


def register_batch(
    source: str,
    payload: bytes,
    extension: str,
    content_type: str,
    record_count: int,
) -> str:
    batch_id = stable_batch_id(source, payload)
    raw_path = write_raw_payload(source, batch_id, extension, payload)
    BATCHES_IN_CYCLE.labels(source=source).inc()
    RECORDS_IN_CYCLE.labels(source=source).inc(max(0, int(record_count)))
    with pg_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO ingestion_batches
                   (batch_id, source, file_name, file_path, content_type,
                    status, record_count)
                   VALUES (%s, %s, %s, %s, %s, 'pending', %s)
                   ON CONFLICT (batch_id) DO NOTHING""",
                (
                    batch_id,
                    source,
                    raw_path.name,
                    str(raw_path),
                    content_type,
                    max(0, int(record_count)),
                ),
            )
    LOG.info(
        "Registered batch source=%s batch_id=%s records=%s path=%s",
        source,
        batch_id,
        record_count,
        raw_path,
    )
    return batch_id


def count_nasa_csv_records(payload: bytes) -> int:
    text = payload.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    required = {"latitude", "longitude", "acq_date"}
    fields = set(reader.fieldnames or [])
    if not required.issubset(fields):
        # NASA sometimes returns a plain-text error with HTTP 200; reject it.
        raise ValueError("NASA response is not the expected FIRMS CSV format")
    return sum(1 for _ in reader)


def fetch_nasa_firms() -> None:
    map_key = required_env("FIRMS_MAP_KEY")
    source = os.getenv("FIRMS_LIVE_SOURCE", "VIIRS_SNPP_NRT").strip()
    bbox = required_env("CALIFORNIA_BBOX").replace(" ", "")
    days = int(os.getenv("FIRMS_DAY_RANGE", "1"))
    if not 1 <= days <= 5:
        raise ValueError("FIRMS_DAY_RANGE must be between 1 and 5")
    url = f"{NASA_AREA_BASE}/{map_key}/{source}/{bbox}/{days}"
    LOG.info("Requesting NASA FIRMS latest data: source=%s day_range=%s", source, days)
    response = requests.get(url, timeout=(15, 90))
    response.raise_for_status()
    payload = response.content
    count = count_nasa_csv_records(payload)
    batch_id = register_batch(
        source="nasa_firms",
        payload=payload,
        extension="csv",
        content_type=response.headers.get("Content-Type", "text/csv"),
        record_count=count,
    )
    LOG.info("NASA FIRMS batch ready: %s (%s records)", batch_id, count)


def load_weather_locations(limit: int) -> list[tuple[float, float]]:
    locations: list[tuple[float, float]] = []
    if GRID_FILE.exists():
        with GRID_FILE.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows.sort(
            key=lambda row: float(row.get("fire_detections_2023_2024") or 0),
            reverse=True,
        )
        for row in rows:
            try:
                locations.append((float(row["grid_lat"]), float(row["grid_lon"])))
            except (KeyError, TypeError, ValueError):
                continue
            if len(locations) >= limit:
                break
    if not locations:
        locations = [
            (41.50, -123.50),
            (42.00, -124.00),
            (38.00, -120.00),
            (34.50, -117.50),
        ][:limit]
    return locations


def count_weather_hours(payload: bytes) -> int:
    data = json.loads(payload.decode("utf-8"))
    locations = data if isinstance(data, list) else [data]
    return sum(len(item.get("hourly", {}).get("time", [])) for item in locations)


def fetch_open_meteo() -> None:
    limit = max(1, min(int(os.getenv("WEATHER_LOCATION_LIMIT", "4")), 10))
    locations = load_weather_locations(limit)
    latitudes = ",".join(f"{lat:.4f}" for lat, _ in locations)
    longitudes = ",".join(f"{lon:.4f}" for _, lon in locations)
    params = {
        "latitude": latitudes,
        "longitude": longitudes,
        "hourly": (
            "temperature_2m,relative_humidity_2m,precipitation,"
            "wind_speed_10m,wind_direction_10m"
        ),
        "forecast_days": 1,
        "timezone": os.getenv("WEATHER_TIMEZONE", "America/Los_Angeles"),
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }
    LOG.info("Requesting Open-Meteo forecast for %s selected grid locations", len(locations))
    response = requests.get(OPEN_METEO_URL, params=params, timeout=(15, 90))
    response.raise_for_status()
    payload = response.content
    count = count_weather_hours(payload)
    batch_id = register_batch(
        source="open_meteo_weather",
        payload=payload,
        extension="json",
        content_type=response.headers.get("Content-Type", "application/json"),
        record_count=count,
    )
    LOG.info("Open-Meteo batch ready: %s (%s hourly rows)", batch_id, count)


def count_csv_records(payload: bytes) -> int:
    text = payload.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    return sum(1 for _ in reader)


def process_csv_inbox() -> None:
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(INBOX_DIR.glob("*.csv"))
    for source_path in files:
        try:
            payload = source_path.read_bytes()
            count = count_csv_records(payload)
            batch_id = register_batch(
                source="csv_inbox",
                payload=payload,
                extension="csv",
                content_type="text/csv",
                record_count=count,
            )
            archive_dir = PROCESSED_DIR / "inbox"
            archive_dir.mkdir(parents=True, exist_ok=True)
            archive_path = archive_dir / f"{batch_id}_{source_path.name}"
            if source_path.exists():
                source_path.replace(archive_path)
            LOG.info("Inbox CSV staged: %s (%s records)", source_path.name, count)
        except Exception as exc:
            LOG.exception("Could not stage inbox file %s: %s", source_path.name, type(exc).__name__)


def rabbit_connection():
    credentials = pika.PlainCredentials(
        required_env("RABBITMQ_DEFAULT_USER"),
        required_env("RABBITMQ_DEFAULT_PASS"),
    )
    params = pika.ConnectionParameters(
        host=os.getenv("RABBITMQ_HOST", "rabbitmq"),
        port=int(os.getenv("RABBITMQ_PORT", "5672")),
        credentials=credentials,
        heartbeat=60,
        blocked_connection_timeout=30,
        connection_attempts=3,
        retry_delay=3,
    )
    return pika.BlockingConnection(params)


def publish_unqueued_batches() -> None:
    """Publish pending DB batches and mark queue_published_at after broker confirm."""
    with pg_connect() as db_conn:
        with db_conn.cursor() as cur:
            cur.execute(
                """SELECT batch_id, source, file_name, file_path, content_type,
                          record_count, created_at
                   FROM ingestion_batches
                   WHERE status = 'pending' AND queue_published_at IS NULL
                   ORDER BY created_at
                   LIMIT 100"""
            )
            batches = cur.fetchall()
    if not batches:
        LOG.info("No unqueued pending batches")
        return

    connection = rabbit_connection()
    try:
        channel = connection.channel()
        channel.exchange_declare(exchange=DLX_NAME, exchange_type="direct", durable=True)
        channel.queue_declare(queue=DLQ_NAME, durable=True)
        channel.queue_bind(queue=DLQ_NAME, exchange=DLX_NAME, routing_key=DLQ_ROUTING_KEY)
        channel.queue_declare(
            queue=QUEUE_NAME,
            durable=True,
            arguments={
                "x-dead-letter-exchange": DLX_NAME,
                "x-dead-letter-routing-key": DLQ_ROUTING_KEY,
            },
        )
        channel.confirm_delivery()

        for batch in batches:
            batch_id, source, file_name, file_path, content_type, record_count, created_at = batch
            body = {
                "schema_version": 1,
                "batch_id": batch_id,
                "source": source,
                "file_name": file_name,
                "file_path": file_path,
                "content_type": content_type,
                "record_count": record_count,
                "created_at": created_at.isoformat() if created_at else None,
                "attempt": 0,
            }
            try:
                # With BlockingChannel publisher confirms enabled, basic_publish()
                # returns None on success and raises on a broker NACK or an
                # unroutable mandatory message. Do not test its return value.
                channel.basic_publish(
                    exchange="",
                    routing_key=QUEUE_NAME,
                    body=json.dumps(body).encode("utf-8"),
                    properties=pika.BasicProperties(
                        delivery_mode=2,
                        content_type="application/json",
                        message_id=batch_id,
                    ),
                    mandatory=True,
                )
            except (pika.exceptions.UnroutableError, pika.exceptions.NackError) as exc:
                global CYCLE_ERROR_COUNT
                CYCLE_ERROR_COUNT += 1
                LOG.error(
                    "RabbitMQ rejected batch=%s reason=%s",
                    batch_id,
                    type(exc).__name__,
                )
                continue

            # Reaching this point means publisher-confirm mode received a
            # broker ACK and mandatory routing did not return the message.
            with pg_connect() as db_conn:
                with db_conn.cursor() as cur:
                    cur.execute(
                        "UPDATE ingestion_batches SET queue_published_at=NOW(), "
                        "updated_at=NOW() WHERE batch_id=%s AND queue_published_at IS NULL",
                        (batch_id,),
                    )
            LOG.info("Published batch to RabbitMQ: %s", batch_id)
    finally:
        if connection.is_open:
            connection.close()


def push_cycle_metrics() -> None:
    gateway = os.getenv("PROMETHEUS_PUSHGATEWAY", "pushgateway:9091").strip()
    if not gateway:
        return
    try:
        push_to_gateway(
            gateway,
            job="wildfire-ingestor",
            grouping_key={"instance": "scheduled-ingestor"},
            registry=METRICS_REGISTRY,
            timeout=3,
        )
    except Exception as exc:
        LOG.warning("Could not push ingestor metrics (%s)", type(exc).__name__)


def run_cycle() -> None:
    global CYCLE_ERROR_COUNT
    started = time.monotonic()
    CYCLE_ERROR_COUNT = 0
    LOG.info("========== INGESTION CYCLE START %s ==========" , utc_now().isoformat())
    try:
        try:
            ensure_schema_compatibility()
        except Exception as exc:
            CYCLE_ERROR_COUNT += 1
            LOG.error("PostgreSQL schema check failed (%s); raw API files will still be attempted", type(exc).__name__)

        for label, function in (("NASA FIRMS", fetch_nasa_firms), ("Open-Meteo", fetch_open_meteo)):
            try:
                function()
            except Exception as exc:
                CYCLE_ERROR_COUNT += 1
                # Avoid logging request exception strings because NASA URLs contain the MAP_KEY.
                LOG.error("%s ingestion failed: %s", label, type(exc).__name__)

        before_inbox = CYCLE_ERROR_COUNT
        process_csv_inbox()
        # process_csv_inbox logs per-file exceptions internally; infer if its error count changed only if instrumented later.

        try:
            publish_unqueued_batches()
        except Exception as exc:
            CYCLE_ERROR_COUNT += 1
            LOG.error("RabbitMQ publish pass failed: %s", type(exc).__name__)
    finally:
        CYCLE_SUCCESS.set(1 if CYCLE_ERROR_COUNT == 0 else 0)
        CYCLE_TIMESTAMP.set(time.time())
        CYCLE_DURATION.set(time.monotonic() - started)
        ERRORS_IN_CYCLE.set(CYCLE_ERROR_COUNT)
        push_cycle_metrics()
        LOG.info("========== INGESTION CYCLE END ==========")


def main() -> int:
    parser = argparse.ArgumentParser(description="Scheduled Wildfire API/file ingestor")
    parser.add_argument("--once", action="store_true", help="run one ingestion cycle and exit")
    args = parser.parse_args()
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    STAGING_ROOT.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    run_cycle()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
