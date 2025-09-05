# # Dockerfile - Optimized for ElevatrAI LLM Server
# FROM python:3.10-slim

# # Set environment variables
# ENV PYTHONDONTWRITEBYTECODE=1 \
#     PYTHONUNBUFFERED=1 \
#     PORT=7860 \
#     HOME=/tmp \
#     HF_HOME=/tmp/hf_home \
#     HUGGINGFACE_HUB_CACHE=/tmp/hf_cache \
#     TRANSFORMERS_CACHE=/tmp/hf_cache \
#     XDG_CACHE_HOME=/tmp/xdg_cache \
#     MODEL_CACHE=/code/models

# # Required for HF Spaces
# LABEL huggingface_hub.type="fastapi"

# # Working directory
# WORKDIR /code

# # Install system dependencies for llama-cpp-python with optimizations
# RUN apt-get update && apt-get install -y --no-install-recommends \
#     build-essential \
#     cmake \
#     wget \
#     git \
#     libopenblas-dev \
#     libgomp1 \
#     && rm -rf /var/lib/apt/lists/*

# # Copy and install requirements
# COPY requirements.txt .

# # Upgrade pip before installing
# RUN pip install --upgrade pip \
#     && pip install --no-cache-dir -r requirements.txt

# # Setup cache directories for models and HF
# RUN mkdir -p /tmp/hf_cache /tmp/models /tmp/llama_cache \
#     && chmod -R 777 /tmp \
#     && mkdir -p /code/models \
#     && chmod -R 777 /code/models

# # Copy application code
# COPY . .

# # Default model settings (can be overridden via env vars)
# ENV MODEL_REPO="second-state/Qwen1.5-1.8B-Chat-GGUF" \
#     MODEL_FILENAME="Qwen1.5-1.8B-Chat-Q2_K.gguf" \
#     N_CTX=1024 

# EXPOSE ${PORT}

# # Start the FastAPI server
# CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers"]




FROM python:3.10-slim

# Space-friendly: reduce layer size, set caches to /tmp
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    HF_HOME=/tmp/hf_home \
    HUGGINGFACE_HUB_CACHE=/tmp/hf_cache \
    TRANSFORMERS_CACHE=/tmp/hf_cache \
    XDG_CACHE_HOME=/tmp/xdg_cache

RUN mkdir -p /tmp/hf_home /tmp/hf_cache /tmp/xdg_cache

WORKDIR /code
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ./app ./app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
