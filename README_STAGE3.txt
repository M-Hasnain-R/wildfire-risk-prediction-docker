WILDFIRE DOCKER — STAGE 3: SCHEDULED INGESTOR

This package adds a scheduled ingestor to the existing Stage 2 Docker Compose project.
It does not replace the existing .env file. Keep your local .env and secrets private.

FILES TO COPY INTO THE PROJECT ROOT:
- docker-compose.yml (replace the current Compose file)
- services/ingestor/Dockerfile
- services/ingestor/requirements.txt
- services/ingestor/entrypoint.sh
- services/ingestor/ingestor.py
- sample_data/sample_sensor_readings.csv

The ingestor:
1. Runs once at container startup and then from a Linux cron schedule every five minutes.
2. Fetches recent NASA FIRMS CSV data using FIRMS_LIVE_SOURCE (defaults to VIIRS_SNPP_NRT).
3. Fetches hourly Open-Meteo forecast data for up to four high-activity training grid locations in one multi-location request.
4. Scans staging/inbox/*.csv and archives accepted files after staging.
5. Saves API/file payload bytes unchanged below staging/raw/.
6. Registers each batch in PostgreSQL ingestion_batches.
7. Publishes durable messages to RabbitMQ wildfire.batches.
8. Declares wildfire.batches.dlq and a dead-letter exchange for workers to use later.

The ingestor automatically adds ingestion_batches.queue_published_at if missing. This supports safe republishing after RabbitMQ is unavailable.

NASA Area API supports a day range of 1 to 5. The live ingestor defaults to one day and uses VIIRS_SNPP_NRT for fresher operational detections; the historical training dataset/source remains unchanged.

STAGE 3 DEPLOYMENT:
1. Copy the included files as described above.
2. Ensure .env already contains FIRMS_MAP_KEY, CALIFORNIA_BBOX, POSTGRES_PASSWORD,
   RABBITMQ_DEFAULT_USER, and RABBITMQ_DEFAULT_PASS.
3. Validate: docker compose config --quiet
4. Rebuild/start: docker compose up -d --build
5. Check: docker compose ps
6. Logs: docker compose logs --tail 100 ingestor
7. Rabbit queues: docker exec wildfire-rabbitmq rabbitmqctl list_queues name messages_ready messages_unacknowledged
8. Database batches: docker exec wildfire-postgres psql -U wildfire_app -d wildfire_db -c
   "SELECT source,status,record_count,queue_published_at FROM ingestion_batches ORDER BY created_at DESC LIMIT 10;"

CSV INBOX DEMO:
Copy sample_data/sample_sensor_readings.csv to staging/inbox/sample_sensor_readings.csv.
The next cron cycle (or container restart) will stage it, register a csv_inbox batch,
and publish its batch message. The original file is archived under staging/processed/inbox/.

IMPORTANT:
At this stage messages accumulate in RabbitMQ because the worker service is Stage 4.
The existing PostgreSQL tables and all three current infra services are retained.
No docker compose down -v command is required.
