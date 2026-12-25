FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY services/worker/requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r /app/requirements.txt
COPY services/worker/worker.py /app/worker.py
COPY services/worker/tests /app/tests
COPY database/migrations/002_worker_support.sql /app/002_worker_support.sql
RUN python -m unittest discover -s /app/tests -p 'test_*.py'
CMD ["python", "/app/worker.py"]
