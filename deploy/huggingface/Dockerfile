# CineMood on a free Hugging Face Space (Docker SDK)
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir "numpy<2" && pip install --no-cache-dir -r requirements.txt huggingface_hub

COPY --chown=user . .
USER user

ENV HOST=0.0.0.0 \
    PORT=7860 \
    DATA_DIR=/app/data \
    CACHE_DIR=/tmp/cinemood-cache \
    PYTHONUNBUFFERED=1

EXPOSE 7860
CMD ["python", "run.py"]
