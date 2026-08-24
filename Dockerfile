# ActiQ — production-friendly image (spec §22)
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first for layer caching.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code (secrets are never baked in; supply at runtime).
COPY actiq/ ./actiq/
COPY data/ ./data/
COPY scripts/ ./scripts/

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 actiq \
    && chown -R actiq:actiq /app
USER actiq

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "actiq.main:app", "--host", "0.0.0.0", "--port", "8000"]
