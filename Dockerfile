# Dockerfile - Optimized for ElevatrAI LLM Server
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

# Install system dependencies for llama-cpp-python with optimizations
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    wget \
    git \
    libopenblas-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy and install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Build llama.cpp from source with Phi-3 support (latest)
RUN git clone https://github.com/ggerganov/llama.cpp.git /tmp/llama.cpp \
    && cd /tmp/llama.cpp \
    && make clean && make -j$(nproc) \
    && pip install --no-cache-dir /tmp/llama.cpp

# Setup cache directories for models and HF
RUN mkdir -p /tmp/hf_cache /tmp/models /tmp/llama_cache \
    && chmod -R 777 /tmp \
    && mkdir -p /code/models \
    && chmod -R 777 /code/models

# Copy application code
COPY . .

# Default model settings (can be overridden via env vars)
ENV MODEL_REPO="microsoft/Phi-3-mini-4k-instruct-gguf" \
    MODEL_FILENAME="Phi-3-mini-4k-instruct-q4.gguf" \
    N_CTX=1024 

EXPOSE ${PORT}

# Start the FastAPI server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers"]
