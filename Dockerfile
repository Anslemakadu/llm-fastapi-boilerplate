# Use an official Python image with slim variant
FROM python:3.10-slim

# Set environment vars
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Hugging Face Spaces FastAPI runtime label
LABEL huggingface_hub.type="fastapi"

# Set working directory
WORKDIR /code

# Install system dependencies required for llama-cpp-python
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY . .

# Create cache directories with proper permissions
RUN mkdir -p /code/models && \
    mkdir -p /code/.cache && \
    mkdir -p /code/.cache/huggingface && \
    mkdir -p /code/.cache/torch && \
    chmod -R 777 /code/.cache && \
    chmod -R 777 /code/models

# Set Hugging Face token if needed (configure in HF Space secrets)
ENV HF_TOKEN=$HF_TOKEN

# Expose port 7860 (standard for HF Spaces)
EXPOSE 7860

# Start FastAPI app with proper host and port binding
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers"]
