# Wildfire Risk Prediction System

A Programming for AI (P4AI) project that combines a machine-learning wildfire-detection prototype with a Docker-based data-ingestion and monitoring platform. The project uses NASA FIRMS satellite observations and Open-Meteo weather data. The ML component provides historical analysis and future FIRMS-detection estimates through Streamlit. The Docker bonus component adds scheduled ingestion, RabbitMQ messaging, four processing workers, PostgreSQL storage, Redis Pub/Sub, FastAPI, a live dashboard, Prometheus, and Grafana.

> **Academic-use and safety limitation:** This is an educational prototype, not an operational fire-warning system. The ML target is whether NASA FIRMS recorded a satellite detection in a selected grid cell on a day. A `0` means no FIRMS detection was recorded; it does not prove that no fire occurred. `predict_proba()` is a model score for the FIRMS-detection label, not a calibrated probability that a real wildfire will occur. Do not use this project for emergency, evacuation, or safety decisions.

## 1. Two related project components

The repository contains two related but distinct data workflows:

1. **ML prediction workflow:** historical California-region data is prepared, a Random Forest model is trained and evaluated, and the original Streamlit app displays historical analysis and predictions for supported grid cells.
2. **Docker live-data workflow (bonus):** the scheduled ingestor fetches recent NASA FIRMS and Open-Meteo data, publishes batch messages to RabbitMQ, and four workers validate, transform, and store them in PostgreSQL. Redis, FastAPI, WebSockets, a live dashboard, Prometheus, and Grafana provide live updates and monitoring.

The ML historical training data and the Docker live-ingestion data have different collection purposes and settings. Do not treat the live NRT ingestion as the same dataset used to train the historical model.

## 2. Project scope and ML component

- **Study area:** California-region rectangular bounding box: `west,south,east,north = -124.5,32.5,-114.1,42.1`. This is not an exact California state polygon and may include neighboring areas.
- **Historical fire data:** NASA FIRMS VIIRS Suomi-NPP Standard Processing (`VIIRS_SNPP_SP`).
- **Historical weather data:** Open-Meteo Historical Forecast API. Future prediction uses the Open-Meteo Forecast API.
- **Historical period:** 1 January 2023 to 31 December 2025.
- **Spatial representation:** 0.5-degree grid cells. The ML pipeline selects up to 80 cells based on FIRMS detection counts in 2023–2024.
- **Prediction unit:** One supported grid cell for one calendar day, using California local date.
- **Target:** `fire_detected = 1` if at least one NASA FIRMS detection was recorded in that grid cell/day; otherwise `0`.
- **Model:** Scikit-learn `RandomForestClassifier` inside a `Pipeline`, with numeric preprocessing through a `ColumnTransformer`.
- **Model selection:** `GridSearchCV` with five-fold `StratifiedKFold` and F1 scoring.
- **ML dashboard:** Streamlit tabs for Future Prediction, Historical EDA, and Model Performance.

### ML workflow

1. `test_apis.py` checks the NASA FIRMS and Open-Meteo connections.
2. `collect_fire_data.py` downloads NASA FIRMS detections in batches of up to five days and saves the raw CSV.
3. `collect_weather_data.py` selects grid cells from 2023–2024 detections, requests historical forecast weather, converts NASA UTC acquisition timestamps to California local dates, and creates one row per grid-cell/day, including days with no recorded FIRMS detection.
4. `train_model.py` reserves 2025 as a chronological future-year holdout, then applies a reproducible stratified `train_test_split` to the 2023–2024 development period. It evaluates a `DummyClassifier` baseline, builds one preprocessing/model Pipeline, and tunes it using `GridSearchCV`.
5. The tuned configuration is refitted on all 2023–2024 development rows and evaluated once on the untouched 2025 chronological holdout. The complete Pipeline is saved with `joblib`.
6. `predict_fire_risk.py` is a command-line prediction test. It accepts one of the supported cells and a date in the next seven days, requests forecast weather, and reloads the saved Pipeline.
7. `app.py` provides the Streamlit dashboard with the same supported-location/date prediction flow, historical EDA, metrics, and feature importance.

### ML training and evaluation details

- Target column: `fire_detected`; binary classification (`0` / `1`).
- The current historical dataset described by the original ML workflow contained 67,420 rows with target `0` and 20,260 rows with target `1` (87,680 rows total). Actual counts may change when source data or collection settings change.
- The script first keeps 2025 separate as the chronological future-year test set. Model development uses only 2023–2024. Within that development period, `train_test_split` creates a reproducible 80/20 stratified internal split with `random_state=42` and `stratify=y`.
- A `DummyClassifier(strategy="most_frequent")` is used as a baseline. Accuracy, F1, precision, recall, and confusion matrices are reported; accuracy alone is not sufficient for imbalanced classes.
- One scikit-learn `Pipeline` contains a `ColumnTransformer` that routes selected numeric features to `SimpleImputer(strategy="median")`, followed by `RandomForestClassifier`. Preprocessing is fitted inside each cross-validation fold to reduce data leakage.
- Input features are numeric coordinates, weather values, month, and day of year. Fire counts and FRP-derived columns are excluded from input features because they would leak information about the target.
- Grid search candidates: `classifier__n_estimators` in `[100, 200]` and `classifier__max_depth` in `[12, 18]`.
- Search uses four parameter combinations and five-fold shuffled `StratifiedKFold`, `random_state=42`, and F1 scoring for positive class `1`. This produces 20 cross-validation fits plus one refit of the best estimator.
- The chronological 2025 result is the more relevant test for later-year generalization. Daily records from the same grid cells can be temporally related, so this evaluation still has limitations.

### ML outputs

- `data/raw/nasa_firms_california_2023_2025.csv`
- `data/raw/open_meteo_historical_forecast_2023_2025.csv`
- `data/processed/selected_grid_cells.csv`
- `data/processed/fire_weather_dataset_2023_2025.csv`
- `models/wildfire_risk_model.joblib` — complete preprocessing + classifier Pipeline and metadata.
- `models/model_evaluation_2025.txt` — baseline, CV, holdout metrics, confusion matrices, best parameters, and interpretation.
- `models/feature_importance.csv` — Random Forest feature importance values.

## 3. Docker bonus architecture

### High-level flow

```mermaid
flowchart TD
    A[NASA FIRMS API] --> I[Scheduled Ingestor]
    B[Open-Meteo API] --> I
    C[CSV Inbox] --> I
    I --> S[Raw Staging + PostgreSQL Batch Registry]
    I --> R[RabbitMQ Durable Queue]
    R --> W1[Worker 1]
    R --> W2[Worker 2]
    R --> W3[Worker 3]
    R --> W4[Worker 4]
    W1 --> DB[(PostgreSQL)]
    W2 --> DB
    W3 --> DB
    W4 --> DB
    W1 --> REDIS[Redis Pub/Sub]
    W2 --> REDIS
    W3 --> REDIS
    W4 --> REDIS
    REDIS --> API[FastAPI + WebSocket]
    DB --> API
    API --> LIVE[Live Dashboard]
    W1 --> PROM[Prometheus]
    W2 --> PROM
    W3 --> PROM
    W4 --> PROM
    API --> PROM
    I --> PGW[Pushgateway]
    PGW --> PROM
    PROM --> G[Grafana]
```

### Docker Compose services

| Service | Purpose | Local URL / port |
|---|---|---|
| `postgres` | Persistent relational storage for detections, weather, batches, and sensor inbox records | `localhost:5432` |
| `rabbitmq` | Durable batch queue, delayed retry queue, and dead-letter queue | Management: `http://localhost:15672`; AMQP: `localhost:5672` |
| `redis` | Best-effort Pub/Sub live notifications from workers to the API | `localhost:6379` |
| `ingestor` | Scheduled NASA/Open-Meteo collection and CSV inbox staging; publishes registered batches | Internal Compose service |
| `worker` | Four worker replicas consume, validate, transform, and store batches | Internal metrics port `9100` per worker |
| `api` | FastAPI read-only endpoints, health, metrics, and WebSocket relay | `http://localhost:8000`; docs: `/docs` |
| `live-dashboard` | Nginx-served live wildfire interface using the API and WebSocket | `http://localhost:8080` |
| `pushgateway` | Receives last-cycle metrics from the short-lived/scheduled ingestor | Internal port `9091` |
| `prometheus` | Scrapes worker, API, RabbitMQ, and Pushgateway metrics | `http://localhost:9090` |
| `grafana` | Provisioned Wildfire Pipeline Health dashboard | `http://localhost:3000` |
| `wildfire-app` | Original ML Streamlit dashboard | `http://localhost:8501` |

The Compose configuration binds published application/database ports to `127.0.0.1` for local evaluation. The Pushgateway is exposed internally to the Compose network rather than published as a host port.

### Docker ingestion behaviour

- The ingestor uses the configured NASA FIRMS live source (default `VIIRS_SNPP_NRT`) and the configured California bounding box. Its NASA source and date range are controlled through `.env` / Compose environment variables.
- The ingestor also requests Open-Meteo forecast data for the configured high-activity grid locations.
- The scheduled ingestor cycle runs periodically (configured in the ingestor service; the current project setup uses a five-minute cycle).
- CSV files placed in `staging/inbox/` are read, registered as `csv_inbox` batches, and archived under `staging/processed/inbox/` after staging.
- Raw API payloads are stored under `staging/raw/` and batch metadata is registered in PostgreSQL `ingestion_batches`.
- Only after RabbitMQ publisher confirmation does the ingestor set `queue_published_at` for a batch.

### Worker behaviour and reliability

- Four worker replicas run through Docker Compose scaling: `docker compose up -d --scale worker=4`.
- Workers consume durable messages from `wildfire.batches` with manual acknowledgements and prefetch configured to one message per worker.
- Workers validate and normalize NASA FIRMS CSV, Open-Meteo JSON, and sensor CSV data before writing to PostgreSQL.
- Duplicate records are handled through database conflict/uniqueness rules and worker-side duplicate checks.
- A processing exception updates the batch attempt count. The worker schedules delayed retries through `wildfire.batches.retry` until the configured maximum (three attempts in the current setup).
- When the maximum attempts are reached, the batch is marked `failed` and routed to `wildfire.batches.dlq`.
- A worker crash before acknowledgement leaves the message unacknowledged; RabbitMQ requeues it when the worker connection closes. The replacement worker can consume it after recovery.
- PostgreSQL is the system of record. Redis Pub/Sub is best-effort live notification and is not used as the durable data store.

### PostgreSQL tables

The Stage 2/3/4 database includes:

- `fire_detections` — normalized satellite fire detections.
- `weather_readings` — normalized Open-Meteo weather records, unique by `(latitude, longitude, observed_at)`.
- `inbox_sensor_readings` — normalized records submitted through the CSV inbox.
- `ingestion_batches` — source, batch status, attempts, file metadata, timestamps, and queue-publish tracking.

The worker applies its additive support migration at startup. Existing database volumes and data should be preserved during normal rebuilds/restarts.

### API, WebSocket, and dashboards

- FastAPI provides read-only pipeline information (summary, batches, fire detections, weather), health, and Prometheus metrics.
- Workers publish a live event to Redis after a successful PostgreSQL commit.
- FastAPI subscribes to Redis and forwards events over a WebSocket to the browser dashboard.
- Nginx serves the live dashboard and proxies same-origin REST/WebSocket requests.
- The original Streamlit ML app remains available separately on port `8501`.

### Monitoring and metrics

- Prometheus scrapes all worker replicas through Docker DNS service discovery (`worker`, port `9100`), not fixed container IPs. It also scrapes the API, RabbitMQ, and Pushgateway.
- The ingestor pushes last-cycle metrics to Pushgateway because it is a scheduled process rather than a continuously scraped worker.
- Grafana provisions the `Wildfire Pipeline Health` dashboard.
- Worker metrics include processed batches, processing failure attempts, permanently dead-lettered batches, rows written, worker busy state, and batch-processing duration.
- The dashboard separates `batches_failed_total` (processing failure attempts) from `batches_dead_lettered_total` (batches permanently sent to the DLQ).
- Worker Prometheus counters are in-memory process counters. Recreating/restarting workers resets their counters; historical DLQ messages already in RabbitMQ are not automatically backfilled into the new counter.

## 4. Project structure

```text
WildfireRiskPrediction_Docker/
├── app.py
├── collect_fire_data.py
├── collect_weather_data.py
├── predict_fire_risk.py
├── train_model.py
├── test_apis.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── README.md
├── data/
│   ├── raw/
│   └── processed/
├── database/
│   ├── init/
│   └── migrations/
├── models/
├── monitoring/
│   ├── prometheus/prometheus.yml
│   └── grafana/
│       ├── dashboards/wildfire-pipeline.json
│       └── provisioning/
├── sample_data/
├── services/
│   ├── ingestor/
│   ├── worker/
│   ├── api/
│   └── live-dashboard/
└── staging/
    ├── raw/
    ├── inbox/
    └── processed/
```

Some generated data, model files, database files, and test archives may be omitted from source control according to `.gitignore` and the instructor's submission requirements.

## 5. Requirements and configuration

- Windows 10/11 (or another OS supported by Docker Desktop and Docker Compose).
- Docker Desktop with Docker Compose v2.
- Internet access for live NASA FIRMS and Open-Meteo ingestion.
- NASA FIRMS MAP_KEY for the NASA API.
- Python 3.10+ for running the original ML scripts outside Docker (the worker image uses Python 3.11).

### Environment file

1. Keep a local `.env` file in the project root.
2. Use `.env.example` as the template for required variable names.
3. Add your NASA FIRMS MAP_KEY and local database/RabbitMQ/Grafana credentials in `.env`.
4. Never upload, paste, or share `.env`; never commit API keys or passwords. Share `.env.example` only after confirming it contains placeholders and no real secrets.
5. Do not overwrite an existing working `.env` when updating other project files.

The Compose file requires the PostgreSQL password and RabbitMQ credentials through environment configuration. NASA FIRMS and California area settings are also supplied through the environment file.

## 6. Run the Docker project

Run the following commands in PowerShell from the project root.

### Validate and build

```powershell
docker compose config --quiet
docker compose build worker ingestor api live-dashboard
```

### Start the full stack with four workers

```powershell
docker compose up -d --scale worker=4
```

This starts the ingestor as part of the full Compose stack. It waits for its required dependencies and resumes its scheduled collection cycle. If only the ingestor service is stopped/exited, start it without deleting volumes:

```powershell
docker compose up -d ingestor
```

### Check services and logs

```powershell
docker compose ps
docker compose logs --tail 80 api
docker compose logs --tail 80 worker
docker compose logs --tail 60 ingestor
```

### Check RabbitMQ queues

```powershell
docker exec wildfire-rabbitmq rabbitmqctl list_queues name messages_ready messages_unacknowledged consumers
```

Expected during an idle/healthy run: the main queue has zero ready/unacknowledged messages and four consumers. The retry queue is normally empty when no retry is pending. The DLQ may contain messages from deliberately invalid test batches; do not purge it just to make the queue display zero.

### Open the local services

| Interface | URL |
|---|---|
| Live wildfire dashboard | `http://localhost:8080` |
| FastAPI Swagger docs | `http://localhost:8000/docs` |
| FastAPI health | `http://localhost:8000/api/health` |
| FastAPI metrics | `http://localhost:8000/metrics` |
| Original Streamlit ML app | `http://localhost:8501` |
| Prometheus | `http://localhost:9090` |
| Prometheus targets | `http://localhost:9090/targets` |
| Grafana | `http://localhost:3000` |
| RabbitMQ management | `http://localhost:15672` |

Grafana and RabbitMQ credentials are configured locally through `.env` / Compose. Do not assume a sample/default password on a shared or network-exposed deployment.

## 7. Run the original ML workflow outside Docker

From the project root, open a PowerShell terminal. If a virtual environment already exists and is active, do not recreate it.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, run this in the same terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Then run the API/data/model scripts in order as needed:

```powershell
python test_apis.py
python collect_fire_data.py
python collect_weather_data.py
python train_model.py
python predict_fire_risk.py
python -m streamlit run app.py
```

The historical collector can recreate its output CSV when a new full collection run starts. Do not rerun collection scripts unless you intend to refresh the historical datasets.

## 8. Validation and test evidence

The Docker bonus component has been exercised with the following tests:

- **Container health:** all 11 Compose services were present; PostgreSQL, RabbitMQ, Redis, API, live dashboard, Streamlit app, and all four workers reported healthy/running at the last infrastructure check. Prometheus, Pushgateway, and Grafana were running.
- **Endpoints:** FastAPI docs, FastAPI metrics, live dashboard, Streamlit ML app, Prometheus health, and Grafana health each returned HTTP 200 in the last endpoint check.
- **Worker scaling:** four worker replicas were started and Prometheus discovered all four worker targets as `up`.
- **CSV inbox:** valid sensor CSV batches were staged, processed, and stored in `inbox_sensor_readings`.
- **Retry/DLQ:** invalid sensor CSV batches were retried up to three attempts, marked `failed`, and sent to the RabbitMQ DLQ.
- **Crash recovery:** a worker was forcefully terminated while its delivery was unacknowledged and blocked on a PostgreSQL table lock. RabbitMQ requeued the message; a replacement worker consumed it after the lock was released; the 12,000-row batch reached `done`.
- **Prometheus/Grafana:** worker scrape targets were all `up`; processing failure attempts and dead-lettered batch counters were both observed. The Grafana panels displayed 3 processing failure attempts and 1 dead-lettered batch during the metric verification test.
- **Current data snapshot during validation:** `fire_detections = 0`, `weather_readings = 192`, and `inbox_sensor_readings = 24,004`. The latest two NASA NRT CSV responses contained only headers and zero observation rows; an empty valid response was handled without a worker crash. The weather batch count reflects received forecast records, while the smaller stored count reflects uniqueness constraints on coordinates/timestamps.

These figures describe the test session and can change with subsequent ingestion, worker restarts, new samples, and source API results. The sensor table includes synthetic test records from the CSV and crash-recovery tests; it is not a count of real-world sensor installations. The three failed CSV batches and three DLQ messages at the last check were intentional invalid-input tests.

## 9. Useful operational commands

```powershell
# Show all services
docker compose ps

# Follow worker logs
docker compose logs -f worker

# Follow ingestor logs
docker compose logs -f ingestor

# Scale workers back to four
docker compose up -d --scale worker=4 worker

# Rebuild worker after changing worker.py
docker compose build worker
docker compose up -d --scale worker=4 --force-recreate worker

# Restart Grafana after changing dashboard provisioning
docker compose restart grafana

# Stop services but keep named volumes and data
docker compose stop

# Start services again
docker compose up -d --scale worker=4
```

**Never use `docker compose down -v`, remove named database/message-broker volumes, reset PostgreSQL, or purge RabbitMQ queues as a routine troubleshooting step.** These actions can permanently remove the persisted test data and messages.

## 10. Troubleshooting notes

- **Worker is unhealthy:** inspect `docker compose logs --tail 100 worker` and verify PostgreSQL, RabbitMQ, and Redis are healthy. Check that the required credentials exist in `.env` without exposing them.
- **Ingestor is exited:** `docker compose up -d ingestor`, then inspect `docker compose logs --tail 100 ingestor`. Exit code `143` commonly indicates the process received a termination signal; inspect the logs and service state before assuming an application bug.
- **Queue has ready messages:** check worker health and logs. Do not purge the queue; workers should consume the durable messages when available.
- **DLQ contains messages:** inspect batch status and error details in `ingestion_batches`. Test-invalid CSV messages are expected in this project.
- **Prometheus worker target is down:** open `http://localhost:9090/targets`, check worker health and port `9100`, and remember that Prometheus discovers worker replicas through Compose DNS.
- **Grafana says `No data`:** check the Prometheus query first. A labelled Counter time series may not exist until that counter has been incremented in the current worker process. Worker restarts reset in-memory counters; old RabbitMQ DLQ messages are not automatically backfilled.
- **No fire detections are displayed:** check the raw NASA FIRMS CSV. A valid response with only a header row means no detections were returned for that requested area/window; it does not necessarily mean the pipeline is broken.

## 11. Viva and demonstration sequence

A practical teacher demonstration can follow this order:

1. Show the project architecture and Docker Compose services.
2. Show `docker compose ps` and explain the four worker replicas.
3. Show the ingestor logs and explain NASA/Open-Meteo batch registration.
4. Show RabbitMQ queues and explain durable messages, acknowledgements, retry, and DLQ.
5. Show PostgreSQL tables and batch status to demonstrate persistent storage.
6. Open the live dashboard and FastAPI docs; explain REST and WebSocket updates.
7. Open Prometheus targets and Grafana; explain worker metrics, processing failures, and dead-lettered batches.
8. Explain the controlled crash-recovery test: unacknowledged message was requeued and processed by a replacement worker.
9. Briefly show the original Streamlit ML dashboard and explain the difference between a FIRMS detection label and a verified real-world fire.

Do not claim a current live fire detection if the NASA feed has returned only an empty CSV during the demo. Explain the observed empty response accurately.

## 12. GitHub and submission notes

- Never upload `.env`; keep `.env.example` as a safe template only.
- Check `.gitignore` before committing. Exclude `.venv`, Python cache, local credentials, database files/volumes, raw secrets, and large generated files unless the instructor explicitly requests them.
- For an offline ML submission, include the required processed CSVs and complete `models/` directory if the submission size limit allows it.
- Include the Docker project files: `docker-compose.yml`, root `Dockerfile`, `services/`, `database/`, `monitoring/`, safe sample data, `.env.example`, and this README.
- Do not include runtime secrets or a copied `.env` in a ZIP or GitHub repository.
- Make meaningful commits from your own GitHub account if the course rubric requires commit evidence.

## 13. Important limitations

- The bounding box is rectangular and not an exact California state polygon.
- ML predictions are limited to supported grid cells; arbitrary locations are not supported.
- The ML target represents a NASA FIRMS satellite detection label, not complete verified fire/no-fire ground truth.
- `predict_proba()` is not a calibrated real-wildfire probability.
- The ML prediction unit is daily and does not predict an exact ignition time.
- NASA NRT may return an empty observation set for a particular area and collection window.
- Weather uniqueness constraints suppress duplicate coordinate/time observations.
- Redis Pub/Sub is best-effort and transient; PostgreSQL remains the durable system of record.
- Prometheus worker Counters are process-local and reset when workers restart or are recreated.
- This is an academic prototype, not an emergency warning or response system.
- 
- 👥 Team Members
Group Project — Programming for AI, 3rd Semester Group Name : "SyNtaX_ErRor"

Member 1: [Muhammad Hasnain Raza (2025-AI-417)]
Member 2: [Urooj Iftikhar (2025-AI-386)]

