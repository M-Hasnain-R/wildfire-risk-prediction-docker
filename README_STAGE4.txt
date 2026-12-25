WILDFIRE RISK PREDICTION — STAGE 4
=================================

This package adds the Stage 4 live data layer to the existing Stage 3 Workers project.
It is adapted to wildfire detections and weather readings rather than copying the sample AQI domain.

FEATURES
--------
1. FastAPI read-only REST endpoints for pipeline summary, batches, fire detections and weather.
2. Worker -> Redis Pub/Sub event after a successful PostgreSQL commit.
3. FastAPI WebSocket that forwards Redis events to the browser.
4. Nginx-served live wildfire dashboard (same-origin REST + WebSocket proxy).
5. Prometheus scraping all worker replicas using DNS service discovery, plus API, RabbitMQ and Pushgateway.
6. Grafana provisioned with a Wildfire Pipeline Health dashboard.
7. Ingestor pushes last-cycle metrics to Pushgateway (cron processes are too short-lived for direct scraping).

BEFORE INSTALLING
-----------------
- Confirm Stage 3 Workers are installed and `docker compose ps` shows 4 healthy workers.
- Back up `.env` privately. Do not upload/share it.
- Do not use `docker compose down -v`, `docker volume rm`, RabbitMQ purge, or database reset.
- This package replaces the root docker-compose.yml and updates worker/ingestor code. Named data volumes
  postgres_data, rabbitmq_data and redis_data are retained with exactly the same names.

COPY MAP
--------
Replace existing files:
- package/docker-compose.yml -> project root/docker-compose.yml
- package/services/worker/worker.py -> project/services/worker/worker.py
- package/services/worker/requirements.txt -> project/services/worker/requirements.txt
- package/services/worker/Dockerfile -> project/services/worker/Dockerfile
- package/services/ingestor/ingestor.py -> project/services/ingestor/ingestor.py
- package/services/ingestor/requirements.txt -> project/services/ingestor/requirements.txt

Add complete folders (merge into existing folders; do not replace parent folders):
- package/services/api/ -> project/services/api/
- package/services/live-dashboard/ -> project/services/live-dashboard/
- package/monitoring/ -> project/monitoring/

Keep all existing files under database/, services/ingestor/entrypoint.sh, staging/, data/, models/,
.env, .env.example and the root Dockerfile. No SQL migration is needed in Stage 4.

DEPLOY
------
From PowerShell in the project root:

1) Validate Compose:
   docker compose config --quiet

2) Build changed/new application images:
   docker compose build worker ingestor api live-dashboard

3) Apply Stage 4 stack and preserve four workers:
   docker compose up -d --scale worker=4

The ingestor service is included in `up`, and its scheduled ingestion will resume. It waits for Postgres,
RabbitMQ and Pushgateway. The queue is not purged; the workers continue consuming any messages still present.

CHECK
-----
   docker compose ps
   docker compose logs --tail 80 api
   docker compose logs --tail 80 worker
   docker compose logs --tail 60 ingestor
   docker exec wildfire-rabbitmq rabbitmqctl list_queues name messages_ready messages_unacknowledged consumers

Open locally:
- Wildfire live dashboard: http://localhost:8080
- FastAPI docs:             http://localhost:8000/docs
- API health:               http://localhost:8000/api/health
- Prometheus:               http://localhost:9090
- Grafana:                  http://localhost:3000 (default local login admin / wildfire-local-admin)
- RabbitMQ management:      http://localhost:15672

SECURITY
--------
Services are bound to 127.0.0.1 for local demo. Grafana's default password is for local evaluation only;
change GRAFANA_ADMIN_PASSWORD in .env before sharing the stack on a network. Never commit .env or secrets.

NOTES
-----
- The dashboard is a visualization of stored observations, not an emergency warning service.
- No fire rows are displayed if NASA FIRMS returns no detections during the fetched window.
- Weather records are unique by (latitude, longitude, observed_at), matching the existing database constraint.
  Repeated forecasts for the same coordinate/time do not create duplicate rows.
- Redis Pub/Sub is best-effort live notification. PostgreSQL remains the system of record, so a Redis outage
  does not cause a committed batch to be retried or lost from the database.
- Prometheus worker discovery uses the Compose service DNS name `worker`, not fixed container IPs.
