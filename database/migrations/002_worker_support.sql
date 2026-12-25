-- Additive worker-stage migration. Safe for databases created by Stage 2/3.
-- It does not delete or rewrite existing batch/data rows.

ALTER TABLE ingestion_batches
    ADD COLUMN IF NOT EXISTS retry_enqueued_attempt INTEGER NOT NULL DEFAULT 0;

ALTER TABLE fire_detections
    ADD COLUMN IF NOT EXISTS frp_intensity TEXT;

CREATE INDEX IF NOT EXISTS idx_ingestion_batches_worker_pickup
    ON ingestion_batches (status, created_at)
    WHERE status IN ('pending', 'processing');
