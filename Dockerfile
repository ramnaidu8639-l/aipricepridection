FROM python:3.12-slim
WORKDIR /app
COPY raithu-work/backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt "gunicorn>=23,<24"
COPY raithu-work/ ./
WORKDIR /app/backend
# Train on the collected data.gov.in prices with the same library versions that serve the model.
RUN python train_model.py
ENV PYTHONUNBUFFERED=1
CMD ["sh", "-c", "exec gunicorn --preload --bind 0.0.0.0:${PORT:-8080} app:app 2>&1"]
