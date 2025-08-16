# Dockerfile - Optimized for ElevatrAI LLM Server (Fast Build)
FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HOME=/tmp \
    HF_HOME=/tmp/hf_home \
    HUGGINGFACE_HUB_CACHE=/tmp/hf_cache \
    TRANSFORMERS_CACHE=/tmp/hf_cache \
    XDG_CACHE_HOME=/tmp/xdg_cache \
    MODEL_CACHE=/code/models

# Required for HF Spaces
LABEL huggingface_hub.type="fastapi"

# Working directory
WORKDIR /code

# Install system dependencies needed for llama-cpp-python
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy and install requirements in two steps for better optimization
COPY requirements.txt .

# Install llama-cpp-python with CPU-optimized pre-built wheel first
RUN pip install --no-cache-dir --only-binary=all llama-cpp-python || \
    pip install --no-cache-dir llama-cpp-python

# Install remaining requirements
RUN pip install --no-cache-dir fastapi uvicorn[standard] huggingface_hub pydantic python-dotenv python-multipart jsonschema

# Setup cache directories for models and HF
RUN mkdir -p /tmp/hf_cache /tmp/models /tmp/llama_cache \
    && chmod -R 777 /tmp \
    && mkdir -p /code/models \
    && chmod -R 777 /code/models

# Copy application code
COPY . .

# Default model settings (updated context size for Phi-3)
ENV MODEL_REPO="microsoft/Phi-3-mini-4k-instruct-gguf" \
    MODEL_FILENAME="Phi-3-mini-4k-instruct-q4.gguf" \
    N_CTX=4096 

EXPOSE ${PORT}

# Start the FastAPI server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers"]