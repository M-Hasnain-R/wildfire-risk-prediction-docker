WILDFIRE RISK PREDICTION — DOCKER STAGE 2

This stage keeps the existing Streamlit application and adds the supporting infrastructure containers:
- PostgreSQL 16 with persistent storage and initial pipeline tables
- RabbitMQ 4 Management with persistent storage
- Redis 7 with append-only persistence

The existing wildfire-app remains on http://localhost:8501.
RabbitMQ management UI: http://localhost:15672
PostgreSQL host port: 5432 (bound to localhost only)
Redis host port: 6379 (bound to localhost only)

SETUP
1. Back up your current docker-compose.yml.
2. Replace docker-compose.yml with this package's docker-compose.yml.
3. Copy database/init/001_schema.sql to the same relative path in the project.
4. Add POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD, RABBITMQ_DEFAULT_USER,
   and RABBITMQ_DEFAULT_PASS to your local .env file. Keep .env private.
5. Run `docker compose config`.
6. Run `docker compose up -d`.
7. Check `docker compose ps` and service logs.

IMPORTANT
- Do not overwrite the existing .env file with .env.example.
- The SQL initialization file runs automatically only when PostgreSQL initializes a new empty volume.
- Do not run `docker compose down -v` unless you intentionally want to delete persistent database/queue/cache data.
- This is Stage 2 infrastructure only. Ingestor, queue consumers/workers, API/WebSocket, Nginx, and monitoring are added in later stages.
