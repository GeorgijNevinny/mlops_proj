FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_PACKAGE_PATH=/model \
    MLFLOW_TRACKING_URI=file:///tmp/mlruns
WORKDIR /service
COPY requirements-container.txt .
RUN pip install --no-cache-dir -r requirements-container.txt && \
    useradd --create-home --uid 10001 appuser
COPY app/ app/
COPY pipeline/config.py pipeline/train.py pipeline/mlflow_model.py pipeline/
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
  CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
