from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

import psycopg2
import redis.asyncio as redis_async
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

LOG = logging.getLogger("wildfire.api")
REDIS_CHANNEL = os.getenv("REDIS_CHANNEL", "wildfire.events")
HTTP_REQUESTS = Counter("api_http_requests_total", "HTTP requests handled by wildfire API", ["method", "path", "status"])
WS_CONNECTIONS = Gauge("api_websocket_connections", "Active wildfire live WebSocket connections")
WS_EVENTS_SENT = Counter("api_websocket_events_sent_total", "Live events sent to dashboard clients")

app = FastAPI(title="Wildfire Live Pipeline API", version="1.0.0")


def db_connect():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "wildfire_db"),
        user=os.getenv("POSTGRES_USER", "wildfire_app"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
        connect_timeout=5,
        application_name="wildfire-live-api",
    )


def query_all(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    try:
        with db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                columns = [item.name for item in cur.description]
                return [dict(zip(columns, row)) for row in cur.fetchall()]
    except Exception as exc:
        LOG.exception("Database query failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Database is temporarily unavailable") from exc


@app.middleware("http")
async def count_http_requests(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path not in {"/metrics", "/api/health"}:
        HTTP_REQUESTS.labels(request.method, path, str(response.status_code)).inc()
    return response


@app.get("/api/health")
def health():
    try:
        with db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return {"status": "ok", "database": "connected"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database check failed: {type(exc).__name__}") from exc


@app.get("/api/summary")
def summary():
    rows = query_all("""
        SELECT
          (SELECT COUNT(*) FROM fire_detections) AS fire_detections,
          (SELECT COUNT(*) FROM weather_readings) AS weather_readings,
          (SELECT COUNT(*) FROM inbox_sensor_readings) AS sensor_readings,
          (SELECT COUNT(*) FROM ingestion_batches WHERE status='pending') AS pending_batches,
          (SELECT COUNT(*) FROM ingestion_batches WHERE status='processing') AS processing_batches,
          (SELECT COUNT(*) FROM ingestion_batches WHERE status='done') AS completed_batches,
          (SELECT COUNT(*) FROM ingestion_batches WHERE status='failed') AS failed_batches,
          (SELECT MAX(observed_at) FROM weather_readings) AS latest_weather_at,
          (SELECT MAX(acquisition_date) FROM fire_detections) AS latest_fire_date
    """)
    return rows[0] if rows else {}


@app.get("/api/fires")
def fires(limit: int = Query(50, ge=1, le=200)):
    return query_all("""
        SELECT id, latitude, longitude, acquisition_date, acquisition_time,
               satellite, confidence, frp, frp_intensity, daynight, created_at
        FROM fire_detections
        ORDER BY acquisition_date DESC NULLS LAST, id DESC
        LIMIT %s
    """, (limit,))


@app.get("/api/weather")
def weather(limit: int = Query(100, ge=1, le=500)):
    return query_all("""
        SELECT id, latitude, longitude, observed_at, temperature_2m,
               relative_humidity_2m, precipitation, wind_speed_10m,
               wind_direction_10m, weather_code
        FROM weather_readings
        ORDER BY observed_at DESC, id DESC
        LIMIT %s
    """, (limit,))


@app.get("/api/batches")
def batches(limit: int = Query(30, ge=1, le=100)):
    return query_all("""
        SELECT batch_id, source, status, record_count, attempts,
               created_at, processed_at, error_message
        FROM ingestion_batches
        ORDER BY created_at DESC
        LIMIT %s
    """, (limit,))


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.websocket("/ws/live")
async def live_socket(websocket: WebSocket):
    await websocket.accept()
    client = redis_async.from_url(
        f"redis://{os.getenv('REDIS_HOST', 'redis')}:{os.getenv('REDIS_PORT', '6379')}/0",
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=3,
    )
    pubsub = client.pubsub()
    receive_task: asyncio.Task | None = None
    WS_CONNECTIONS.inc()
    try:
        await pubsub.subscribe(REDIS_CHANNEL)
        await websocket.send_json({"event": "connected", "channel": REDIS_CHANNEL, "time": datetime.now(timezone.utc).isoformat()})
        receive_task = asyncio.create_task(websocket.receive_text())
        while True:
            redis_task = asyncio.create_task(pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0))
            done, pending = await asyncio.wait(
                {receive_task, redis_task},
                timeout=1.2,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if receive_task in done:
                # Client text is not used; receiving it also detects browser disconnects.
                receive_task.result()
                receive_task = asyncio.create_task(websocket.receive_text())
            if redis_task in done:
                message = redis_task.result()
                if message and message.get("type") == "message":
                    await websocket.send_text(message["data"])
                    WS_EVENTS_SENT.inc()
            else:
                redis_task.cancel()
                await asyncio.gather(redis_task, return_exceptions=True)
    except WebSocketDisconnect:
        LOG.info("Dashboard WebSocket disconnected")
    except Exception as exc:
        LOG.warning("WebSocket stream ended (%s)", type(exc).__name__)
    finally:
        if receive_task and not receive_task.done():
            receive_task.cancel()
            await asyncio.gather(receive_task, return_exceptions=True)
        WS_CONNECTIONS.dec()
        try:
            await pubsub.unsubscribe(REDIS_CHANNEL)
            await pubsub.aclose()
            await client.aclose()
        except Exception:
            pass
