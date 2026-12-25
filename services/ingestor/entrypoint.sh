#!/bin/sh
set -eu

mkdir -p /app/staging/inbox /app/staging/raw /app/staging/processed
: > /app/staging/ingestor.log

# Cron does not reliably inherit Docker's complete environment. Write a private
# shell environment file inside the container for the scheduled job.
python - <<'PY'
import os
import shlex
from pathlib import Path

path = Path('/app/.ingestor_env')
with path.open('w', encoding='utf-8') as handle:
    for key, value in sorted(os.environ.items()):
        handle.write(f'export {key}={shlex.quote(value)}\n')
os.chmod(path, 0o600)
PY

CRON_EXPR="${INGEST_CRON:-*/5 * * * *}"
printf '%s root /bin/sh -c ". /app/.ingestor_env; cd /app && /usr/local/bin/python /app/ingestor.py --once" >> /app/staging/ingestor.log 2>&1\n' "$CRON_EXPR" > /etc/cron.d/wildfire-ingestor
chmod 0644 /etc/cron.d/wildfire-ingestor

cron
printf '%s\n' "[$(date -Iseconds)] Ingestor container started; schedule: ${CRON_EXPR}" >> /app/staging/ingestor.log

# Execute one cycle immediately so the demo does not have to wait for the next cron tick.
python /app/ingestor.py --once >> /app/staging/ingestor.log 2>&1 || true

exec tail -n 100 -F /app/staging/ingestor.log
