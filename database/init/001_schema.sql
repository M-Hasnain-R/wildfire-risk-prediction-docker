-- Core batch tracking and normalized storage for the Wildfire data pipeline.
-- This script runs automatically only when PostgreSQL initializes an EMPTY data volume.

CREATE TABLE IF NOT EXISTS ingestion_batches (
    batch_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    content_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'processing', 'done', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    record_count INTEGER NOT NULL DEFAULT 0 CHECK (record_count >= 0),
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    processed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_ingestion_batches_status_created
    ON ingestion_batches (status, created_at);

CREATE TABLE IF NOT EXISTS fire_detections (
    id BIGSERIAL PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES ingestion_batches(batch_id),
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    acquisition_date DATE,
    acquisition_time TEXT,
    satellite TEXT,
    instrument TEXT,
    confidence TEXT,
    frp DOUBLE PRECISION,
    daynight TEXT,
    raw_record JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (batch_id, latitude, longitude, acquisition_date, acquisition_time, satellite, instrument)
);

CREATE INDEX IF NOT EXISTS idx_fire_detections_acquisition
    ON fire_detections (acquisition_date, latitude, longitude);

CREATE TABLE IF NOT EXISTS weather_readings (
    id BIGSERIAL PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES ingestion_batches(batch_id),
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    temperature_2m DOUBLE PRECISION,
    relative_humidity_2m DOUBLE PRECISION,
    precipitation DOUBLE PRECISION,
    wind_speed_10m DOUBLE PRECISION,
    wind_direction_10m DOUBLE PRECISION,
    weather_code INTEGER,
    raw_record JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (latitude, longitude, observed_at)
);

CREATE INDEX IF NOT EXISTS idx_weather_readings_observed
    ON weather_readings (observed_at, latitude, longitude);

CREATE TABLE IF NOT EXISTS inbox_sensor_readings (
    id BIGSERIAL PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES ingestion_batches(batch_id),
    sensor_id TEXT,
    observed_at TIMESTAMPTZ,
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION,
    temperature_c DOUBLE PRECISION,
    humidity_pct DOUBLE PRECISION,
    wind_speed_kmh DOUBLE PRECISION,
    precipitation_mm DOUBLE PRECISION,
    raw_record JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_inbox_sensor_readings_batch
    ON inbox_sensor_readings (batch_id);
