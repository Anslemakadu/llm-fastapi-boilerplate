# -----------------------------
# LLM FastAPI Boilerplate Dockerfile
# -----------------------------
# Base: lightweight Python image
FROM python:3.10-slim

# Avoid writing .pyc files, enable unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Configure Hugging Face & cache dirs (ephemeral for HF Spaces / CI/CD)
ENV HOME=/tmp \
    HF_HOME=/tmp/hf_home \
    HUGGINGFACE_HUB_CACHE=/tmp/hf_cache \
    TRANSFORMERS_CACHE=/tmp/hf_cache \
    XDG_CACHE_HOME=/tmp/xdg_cache

# Create cache dirs and fix permissions
RUN mkdir -p /tmp/hf_home /tmp/hf_cache /tmp/xdg_cache && \
    chmod -R 777 /tmp/hf_home /tmp/hf_cache /tmp/xdg_cache

# Set working directory
WORKDIR /code

# Install system build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
 && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app source
COPY ./app ./app

# Expose FastAPI port
EXPOSE 8000

# Run the server (Uvicorn)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
