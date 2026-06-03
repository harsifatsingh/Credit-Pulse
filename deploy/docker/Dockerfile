FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV CREDITPULSE_MODEL=/app/artifacts/creditpulse_model.pkl

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir -e ".[api]"

COPY artifacts ./artifacts

EXPOSE 8000
CMD ["uvicorn", "creditpulse.api:app", "--host", "0.0.0.0", "--port", "8000"]

