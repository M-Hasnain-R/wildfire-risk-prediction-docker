from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import signal
import socket
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pika
import psycopg2
import redis
from prometheus_client import Counter, Gauge, Histogram, start_http_server
from psycopg2.extras import Json, execute_values

LOG = logging.getLogger("wildfire.worker")

QUEUE_NAME = os.getenv("RABBITMQ_QUEUE", "wildfire.batches")
DLX_NAME = os.getenv("RABBITMQ_DLX", "wildfire.batches.dlx")
DLQ_NAME = os.getenv("RABBITMQ_DLQ", "wildfire.batches.dlq")
DLQ_ROUTING_KEY = os.getenv("RABBITMQ_DLQ_ROUTING_KEY", "wildfire.batches.dead")
RETRY_QUEUE = os.getenv("RABBITMQ_RETRY_QUEUE", f"{QUEUE_NAME}.retry")
RETRY_DELAY_MS = max(1000, int(os.getenv("WORKER_RETRY_DELAY_MS", "10000")))
MAX_ATTEMPTS = max(1, int(os.getenv("WORKER_MAX_ATTEMPTS", "3")))
PREFETCH = max(1, int(os.getenv("WORKER_PREFETCH", "1")))
METRICS_PORT = int(os.getenv("WORKER_METRICS_PORT", "9100"))
STAGING_ROOT = Path(os.getenv("STAGING_DIR", "/app/staging")).resolve()
WEATHER_TIMEZONE = os.getenv("WEATHER_TIMEZONE", "America/Los_Angeles")
WORKER_ID = os.getenv("WORKER_ID", socket.gethostname())
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_CHANNEL = os.getenv("REDIS_CHANNEL", "wildfire.events")

BATCHES_PROCESSED = Counter("batches_processed", "Successfully processed batches", ["source"])
BATCHES_FAILED = Counter("batches_failed", "Batch processing failure attempts", ["source"])
BATCHES_DEAD_LETTERED = Counter(
    "batches_dead_lettered",
    "Batches permanently failed and routed to the dead-letter queue",
    ["source"],
)
BATCH_PROCESSING_SECONDS = Histogram(
    "batch_processing_seconds", "Batch processing duration in seconds", ["source"]
)
ROWS_WRITTEN = Counter("rows_written", "Rows inserted by workers", ["table"])
WORKER_BUSY = Gauge("worker_busy", "Whether this worker is processing a batch")


class BatchNotFound(Exception):
    pass


class InvalidBatch(Exception):
    pass


def required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Required environment variable is missing: {name}")
    return value


def pg_connect():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "wildfire_db"),
        user=os.getenv("POSTGRES_USER", "wildfire_app"),
        password=required_env("POSTGRES_PASSWORD"),
        connect_timeout=10,
        application_name=f"wildfire-worker-{WORKER_ID}",
    )


def rabbit_connection() -> pika.BlockingConnection:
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
        connection_attempts=10,
        retry_delay=3,
    )
    return pika.BlockingConnection(params)


def ensure_schema() -> None:
    """Apply only additive columns/indexes; preserve existing pipeline data."""
    # The migration is baked into the image at this fixed path.
    migration = Path("/app/002_worker_support.sql")
    if not migration.exists():
        raise RuntimeError("Worker migration file is missing from image")
    sql = migration.read_text(encoding="utf-8")
    with pg_connect() as conn:
        with conn.cursor() as cur:
            # Serialize first-start migrations when Compose launches four replicas.
            cur.execute("SELECT pg_advisory_xact_lock(2026122501)")
            for statement in sql.split(";"):
                if statement.strip():
                    cur.execute(statement)


def finite_float(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def valid_coordinates(latitude: Any, longitude: Any) -> tuple[float, float] | None:
    lat = finite_float(latitude)
    lon = finite_float(longitude)
    if lat is None or lon is None:
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


def parse_local_datetime(value: Any, tz_name: str = WEATHER_TIMEZONE) -> datetime | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        try:
            parsed = parsed.replace(tzinfo=ZoneInfo(tz_name))
        except Exception:
            parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def parse_acquisition_date(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value).strip())
    except (TypeError, ValueError):
        return None


def classify_frp(frp: float | None) -> str | None:
    if frp is None:
        return None
    if frp < 10:
        return "Low"
    if frp < 50:
        return "Medium"
    return "High"


def load_batch_file(file_path: str) -> bytes:
    candidate = Path(file_path).resolve()
    try:
        candidate.relative_to(STAGING_ROOT)
    except ValueError as exc:
        raise InvalidBatch("Batch file path is outside the shared staging directory") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"Staged batch file does not exist: {candidate.name}")
    return candidate.read_bytes()


def parse_nasa_csv(payload: bytes) -> list[tuple[Any, ...]]:
    text = payload.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    required = {"latitude", "longitude", "acq_date"}
    if not required.issubset(set(reader.fieldnames or [])):
        raise InvalidBatch("NASA FIRMS CSV is missing required columns")

    rows: list[tuple[Any, ...]] = []
    seen: set[tuple[Any, ...]] = set()
    for raw in reader:
        coords = valid_coordinates(raw.get("latitude"), raw.get("longitude"))
        acq_date = parse_acquisition_date(raw.get("acq_date"))
        if coords is None or acq_date is None:
            continue

        acq_time_raw = str(raw.get("acq_time") or "").strip()
        acq_time = acq_time_raw.zfill(4) if acq_time_raw.isdigit() else None
        if acq_time is not None and len(acq_time) != 4:
            continue

        frp = finite_float(raw.get("frp"))
        if frp is not None and frp <= 0:
            continue

        latitude, longitude = coords
        satellite = (raw.get("satellite") or None)
        instrument = (raw.get("instrument") or None)
        identity = (latitude, longitude, acq_date, acq_time, satellite, instrument)
        if identity in seen:
            continue
        seen.add(identity)

        rows.append((
            latitude,
            longitude,
            acq_date,
            acq_time,
            satellite,
            instrument,
            (raw.get("confidence") or None),
            frp,
            (raw.get("daynight") or None),
            Json(raw),
            classify_frp(frp),
        ))
    return rows


def parse_weather_json(payload: bytes) -> list[tuple[Any, ...]]:
    try:
        decoded = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidBatch("Open-Meteo response is not valid JSON") from exc

    locations = decoded if isinstance(decoded, list) else [decoded]
    if not locations or not any(
        isinstance(item, dict) and isinstance(item.get("hourly"), dict)
        and isinstance(item.get("hourly", {}).get("time"), list)
        for item in locations
    ):
        raise InvalidBatch("Open-Meteo response does not contain hourly forecast data")
    rows: list[tuple[Any, ...]] = []
    seen: set[tuple[float, float, datetime]] = set()

    for location in locations:
        if not isinstance(location, dict):
            continue
        coords = valid_coordinates(location.get("latitude"), location.get("longitude"))
        hourly = location.get("hourly") or {}
        if coords is None or not isinstance(hourly, dict):
            continue

        times = hourly.get("time") or []
        columns = {
            "temperature_2m": hourly.get("temperature_2m") or [],
            "relative_humidity_2m": hourly.get("relative_humidity_2m") or [],
            "precipitation": hourly.get("precipitation") or [],
            "wind_speed_10m": hourly.get("wind_speed_10m") or [],
            "wind_direction_10m": hourly.get("wind_direction_10m") or [],
            "weather_code": hourly.get("weather_code") or [],
        }
        latitude, longitude = coords
        for index, time_value in enumerate(times):
            observed_at = parse_local_datetime(time_value)
            if observed_at is None:
                continue

            def at(name: str) -> Any:
                values = columns[name]
                return values[index] if index < len(values) else None

            humidity = finite_float(at("relative_humidity_2m"))
            if humidity is not None and not 0 <= humidity <= 100:
                humidity = None
            precipitation = finite_float(at("precipitation"))
            if precipitation is not None and precipitation < 0:
                precipitation = None
            wind_speed = finite_float(at("wind_speed_10m"))
            if wind_speed is not None and wind_speed < 0:
                wind_speed = None
            wind_direction = finite_float(at("wind_direction_10m"))
            temperature = finite_float(at("temperature_2m"))
            weather_code_float = finite_float(at("weather_code"))
            weather_code = int(weather_code_float) if weather_code_float is not None else None

            identity = (latitude, longitude, observed_at)
            if identity in seen:
                continue
            seen.add(identity)
            raw_record = {
                "latitude": latitude,
                "longitude": longitude,
                "time": time_value,
                "temperature_2m": at("temperature_2m"),
                "relative_humidity_2m": at("relative_humidity_2m"),
                "precipitation": at("precipitation"),
                "wind_speed_10m": at("wind_speed_10m"),
                "wind_direction_10m": at("wind_direction_10m"),
                "weather_code": at("weather_code"),
            }
            rows.append((
                latitude, longitude, observed_at, temperature, humidity,
                precipitation, wind_speed, wind_direction, weather_code, Json(raw_record),
            ))
    return rows


def parse_sensor_csv(payload: bytes) -> list[tuple[Any, ...]]:
    text = payload.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    required = {"sensor_id", "observed_at", "latitude", "longitude"}
    if not required.issubset(set(reader.fieldnames or [])):
        raise InvalidBatch("Sensor CSV is missing required columns")

    rows: list[tuple[Any, ...]] = []
    seen: set[tuple[Any, ...]] = set()
    for raw in reader:
        coords = valid_coordinates(raw.get("latitude"), raw.get("longitude"))
        observed_at = parse_local_datetime(raw.get("observed_at"))
        sensor_id = (raw.get("sensor_id") or "").strip() or None
        if coords is None or observed_at is None:
            continue

        temperature = finite_float(raw.get("temperature_c"))
        humidity = finite_float(raw.get("humidity_pct"))
        wind_speed = finite_float(raw.get("wind_speed_kmh"))
        precipitation = finite_float(raw.get("precipitation_mm"))
        if humidity is not None and not 0 <= humidity <= 100:
            continue
        if wind_speed is not None and wind_speed < 0:
            continue
        if precipitation is not None and precipitation < 0:
            continue

        latitude, longitude = coords
        identity = (sensor_id, observed_at, latitude, longitude)
        if identity in seen:
            continue
        seen.add(identity)
        rows.append((
            sensor_id, observed_at, latitude, longitude, temperature,
            humidity, wind_speed, precipitation, Json(raw),
        ))
    return rows


def insert_fire_rows(cur, batch_id: str, rows: list[tuple[Any, ...]]) -> int:
    if not rows:
        return 0
    sql = """INSERT INTO fire_detections
        (batch_id, latitude, longitude, acquisition_date, acquisition_time,
         satellite, instrument, confidence, frp, daynight, raw_record, frp_intensity)
        VALUES %s ON CONFLICT DO NOTHING"""
    values = [(batch_id, *row) for row in rows]
    return execute_values_count(cur, sql, values)


def execute_values_count(cur, sql: str, rows: list[tuple[Any, ...]]) -> int:
    total = 0
    page_size = 500
    for start in range(0, len(rows), page_size):
        page = rows[start:start + page_size]
        execute_values(cur, sql, page, page_size=page_size)
        total += max(0, cur.rowcount)
    return total


def insert_weather_rows(cur, batch_id: str, rows: list[tuple[Any, ...]]) -> int:
    if not rows:
        return 0
    sql = """INSERT INTO weather_readings
        (batch_id, latitude, longitude, observed_at, temperature_2m,
         relative_humidity_2m, precipitation, wind_speed_10m,
         wind_direction_10m, weather_code, raw_record)
        VALUES %s ON CONFLICT (latitude, longitude, observed_at) DO NOTHING"""
    values = [(batch_id, *row) for row in rows]
    return execute_values_count(cur, sql, values)


def insert_sensor_rows(cur, batch_id: str, rows: list[tuple[Any, ...]]) -> int:
    if not rows:
        return 0
    # Deduplicate within the batch (parser) and against already stored sensor rows.
    total = 0
    for row in rows:
        cur.execute(
            """INSERT INTO inbox_sensor_readings
               (batch_id, sensor_id, observed_at, latitude, longitude, temperature_c,
                humidity_pct, wind_speed_kmh, precipitation_mm, raw_record)
               SELECT %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
               WHERE NOT EXISTS (
                   SELECT 1 FROM inbox_sensor_readings
                   WHERE sensor_id IS NOT DISTINCT FROM %s
                     AND observed_at IS NOT DISTINCT FROM %s
                     AND latitude IS NOT DISTINCT FROM %s
                     AND longitude IS NOT DISTINCT FROM %s
               )""",
            (batch_id, *row, *row[:4]),
        )
        total += max(0, cur.rowcount)
    return total


def transform_and_store(cur, batch_id: str, source: str, file_path: str) -> dict[str, int]:
    payload = load_batch_file(file_path)
    if source == "nasa_firms":
        rows = parse_nasa_csv(payload)
        written = insert_fire_rows(cur, batch_id, rows)
        return {"fire_detections": written, "input_rows": len(rows)}
    if source == "open_meteo_weather":
        rows = parse_weather_json(payload)
        written = insert_weather_rows(cur, batch_id, rows)
        return {"weather_readings": written, "input_rows": len(rows)}
    if source == "csv_inbox":
        rows = parse_sensor_csv(payload)
        written = insert_sensor_rows(cur, batch_id, rows)
        return {"inbox_sensor_readings": written, "input_rows": len(rows)}
    raise InvalidBatch(f"Unsupported batch source: {source}")


def process_batch(batch_id: str, message_attempt: int) -> dict[str, Any]:
    """Lock one batch, write normalized rows, and mark done in one DB transaction."""
    with pg_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT source, file_path, status, attempts
                   FROM ingestion_batches WHERE batch_id=%s FOR UPDATE""",
                (batch_id,),
            )
            batch = cur.fetchone()
            if batch is None:
                raise BatchNotFound(f"No ingestion_batches row for {batch_id}")

            source, file_path, status, db_attempts = batch
            if status == "done":
                return {"state": "already_done", "source": source, "counts": {}}
            if status == "failed":
                return {"state": "already_failed", "source": source, "counts": {}}
            if message_attempt < int(db_attempts):
                return {"state": "stale", "source": source, "counts": {}}

            cur.execute(
                "UPDATE ingestion_batches SET status='processing', updated_at=NOW() WHERE batch_id=%s",
                (batch_id,),
            )
            counts = transform_and_store(cur, batch_id, source, file_path)
            cur.execute(
                """UPDATE ingestion_batches
                   SET status='done', processed_at=NOW(), updated_at=NOW(), error_message=NULL
                   WHERE batch_id=%s""",
                (batch_id,),
            )
            return {"state": "done", "source": source, "counts": counts}


def record_failure(batch_id: str, error: Exception) -> tuple[str, int, str]:
    safe_error = f"{type(error).__name__}: {str(error)[:400]}"
    with pg_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """UPDATE ingestion_batches
                   SET attempts=attempts+1,
                       status=CASE WHEN attempts+1 >= %s THEN 'failed' ELSE 'pending' END,
                       error_message=%s,
                       updated_at=NOW()
                   WHERE batch_id=%s
                   RETURNING source, attempts, status""",
                (MAX_ATTEMPTS, safe_error, batch_id),
            )
            result = cur.fetchone()
            if result is None:
                raise BatchNotFound(f"Batch disappeared while recording failure: {batch_id}")
            source, attempts, status = result
            return source, int(attempts), status


def publish_retry_if_needed(channel: pika.adapters.blocking_connection.BlockingChannel, body: dict[str, Any]) -> bool:
    """Publish one delayed retry per DB attempt; duplicate old messages are acknowledged."""
    batch_id = str(body.get("batch_id", ""))
    if not batch_id:
        raise InvalidBatch("Retry message has no batch_id")

    with pg_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT status, attempts, retry_enqueued_attempt
                   FROM ingestion_batches WHERE batch_id=%s FOR UPDATE""",
                (batch_id,),
            )
            row = cur.fetchone()
            if row is None:
                raise BatchNotFound(f"No ingestion_batches row for retry {batch_id}")
            status, attempts, retry_enqueued_attempt = row
            attempts = int(attempts)
            retry_enqueued_attempt = int(retry_enqueued_attempt)
            if status in {"done", "failed"} or attempts <= 0 or retry_enqueued_attempt >= attempts:
                return False

            retry_body = dict(body)
            retry_body["attempt"] = attempts
            channel.basic_publish(
                exchange="",
                routing_key=RETRY_QUEUE,
                body=json.dumps(retry_body).encode("utf-8"),
                properties=pika.BasicProperties(
                    delivery_mode=2,
                    content_type="application/json",
                    message_id=batch_id,
                    headers={"x-worker-retry-attempt": attempts},
                ),
                mandatory=True,
            )
            cur.execute(
                """UPDATE ingestion_batches
                   SET retry_enqueued_attempt=%s, updated_at=NOW()
                   WHERE batch_id=%s""",
                (attempts, batch_id),
            )
            return True


def declare_topology(channel: pika.adapters.blocking_connection.BlockingChannel) -> None:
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
    channel.queue_declare(
        queue=RETRY_QUEUE,
        durable=True,
        arguments={
            "x-message-ttl": RETRY_DELAY_MS,
            "x-dead-letter-exchange": "",
            "x-dead-letter-routing-key": QUEUE_NAME,
        },
    )
    channel.basic_qos(prefetch_count=PREFETCH)
    channel.confirm_delivery()



def publish_live_event(batch_id: str, source: str, counts: dict[str, int]) -> None:
    """Publish a best-effort live event after the database transaction commits."""
    client = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
    event = {
        "event": "batch_processed",
        "batch_id": batch_id,
        "source": source,
        "counts": counts,
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "worker_id": WORKER_ID,
    }
    try:
        client.publish(REDIS_CHANNEL, json.dumps(event, separators=(",", ":")))
    finally:
        client.close()


def on_message(channel, method, properties, body: bytes) -> None:
    started = time.monotonic()
    WORKER_BUSY.set(1)
    source_label = "unknown"
    try:
        try:
            message = json.loads(body.decode("utf-8"))
            if not isinstance(message, dict):
                raise InvalidBatch("Queue message payload must be a JSON object")
            batch_id = str(message.get("batch_id", "")).strip()
            message_attempt = int(message.get("attempt", 0))
            if not batch_id or message_attempt < 0:
                raise InvalidBatch("Message is missing batch_id or has invalid attempt")
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError, InvalidBatch) as exc:
            LOG.error("Rejecting malformed queue message (%s)", type(exc).__name__)
            channel.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
            return

        try:
            result = process_batch(batch_id, message_attempt)
            source_label = result.get("source") or "unknown"
            state = result["state"]

            if state == "stale":
                publish_retry_if_needed(channel, message)
                channel.basic_ack(delivery_tag=method.delivery_tag)
                LOG.info("Acknowledged stale duplicate; batch=%s attempt=%s", batch_id, message_attempt)
                return
            if state in {"already_done", "already_failed"}:
                channel.basic_ack(delivery_tag=method.delivery_tag)
                LOG.info("Acknowledged duplicate batch=%s state=%s", batch_id, state)
                return

            counts = result.get("counts", {})
            for table_name, count in counts.items():
                if table_name != "input_rows":
                    ROWS_WRITTEN.labels(table=table_name).inc(count)
            BATCHES_PROCESSED.labels(source=source_label).inc()
            LOG.info("Processed batch=%s source=%s counts=%s", batch_id, source_label, counts)
            # Redis is a live-notification layer, not the system of record.
            # A Redis outage must not roll back or retry an already committed DB batch.
            try:
                publish_live_event(batch_id, source_label, counts)
            except Exception as redis_exc:
                LOG.warning(
                    "Live event publish skipped for batch=%s (%s)",
                    batch_id, type(redis_exc).__name__,
                )
            channel.basic_ack(delivery_tag=method.delivery_tag)

        except BatchNotFound as exc:
            LOG.error("Sending unknown batch to DLQ: %s", type(exc).__name__)
            channel.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
            LOG.error("Database unavailable; requeueing batch=%s (%s)", batch_id, type(exc).__name__)
            channel.basic_nack(delivery_tag=method.delivery_tag, requeue=True)
        except Exception as exc:
            LOG.exception("Batch processing failed: batch=%s error=%s", batch_id, type(exc).__name__)
            try:
                source_label, attempts, status = record_failure(batch_id, exc)
                BATCHES_FAILED.labels(source=source_label or "unknown").inc()
                if status == "failed":
                    # Count only terminal failures that are routed to the DLQ.
                    # The processing-failure counter above still counts every failed attempt.
                    BATCHES_DEAD_LETTERED.labels(source=source_label or "unknown").inc()
                    LOG.error("Batch reached %s failures and is sent to DLQ: %s", attempts, batch_id)
                    channel.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
                else:
                    publish_retry_if_needed(channel, message)
                    channel.basic_ack(delivery_tag=method.delivery_tag)
                    LOG.warning("Scheduled retry %s/%s for batch=%s", attempts, MAX_ATTEMPTS, batch_id)
            except (psycopg2.OperationalError, psycopg2.InterfaceError, pika.exceptions.AMQPError):
                LOG.exception("Could not safely schedule retry; requeueing original batch=%s", batch_id)
                channel.basic_nack(delivery_tag=method.delivery_tag, requeue=True)
    finally:
        WORKER_BUSY.set(0)
        BATCH_PROCESSING_SECONDS.labels(source=source_label).observe(time.monotonic() - started)


def main() -> int:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s [%(process)d]: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    ensure_schema()
    start_http_server(METRICS_PORT, addr="0.0.0.0")
    LOG.info(
        "Worker starting id=%s queue=%s retry_queue=%s max_attempts=%s",
        WORKER_ID, QUEUE_NAME, RETRY_QUEUE, MAX_ATTEMPTS,
    )

    connection = rabbit_connection()
    try:
        channel = connection.channel()
        declare_topology(channel)
        channel.basic_consume(queue=QUEUE_NAME, on_message_callback=on_message, auto_ack=False)
        LOG.info("Worker ready and waiting for messages")
        channel.start_consuming()
    except KeyboardInterrupt:
        LOG.info("Worker shutdown requested")
        try:
            if connection.is_open:
                connection.close()
        except Exception:
            pass
    finally:
        if connection.is_open:
            connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
