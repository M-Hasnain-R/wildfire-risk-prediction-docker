WILDFIRE RISK PREDICTION — DOCKER STAGE 1

This stage runs the existing Streamlit app in a Docker container. It does not yet implement the full bonus-project pipeline (scheduled ingestor, staging batches, RabbitMQ, worker replicas, PostgreSQL, Redis, FastAPI/WebSocket, Nginx, Prometheus, Pushgateway, and Grafana). Those services will be added in later stages.

Copy these three files into the root of WildfireRiskPrediction_Docker:
  Dockerfile
  docker-compose.yml
  .dockerignore

The project root must also contain:
  requirements.txt
  app.py
  data/processed/fire_weather_dataset_2023_2025.csv
  data/processed/selected_grid_cells.csv
  models/wildfire_risk_model.joblib
  models/model_evaluation_2025.txt
  models/feature_importance.csv

From PowerShell in the project root, run:
  docker compose config
  docker compose up --build -d
  docker compose ps

Open:
  http://localhost:8501

Stop this stage with:
  docker compose down

The data and model folders are mounted read-only from the host. They are not copied into the image. The .env file is not copied into the image or passed to this Streamlit-only service.
