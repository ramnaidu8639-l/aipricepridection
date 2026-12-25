FROM python:3.12-slim
WORKDIR /app
COPY raithu-work/backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt "gunicorn>=23,<24"
COPY raithu-work/ ./
WORKDIR /app/backend
ENV PYTHONUNBUFFERED=1
CMD ["sh", "-c", "exec gunicorn --preload --bind 0.0.0.0:${PORT:-8080} app:app 2>&1"]
