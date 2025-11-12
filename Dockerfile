# Dockerfile for ActiQ (placeholder)
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . /app
EXPOSE 8000
# CMD ["uvicorn", "actiq.api_service:app", "--host", "0.0.0.0", "--port", "8000"]
