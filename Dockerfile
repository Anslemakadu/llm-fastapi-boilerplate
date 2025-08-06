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

# Create models directory
RUN mkdir -p /code/models

# Note: The phi-2.Q4_K_M.gguf model should be mounted or copied from HF Space
# The model will be available in the HF Space at runtime

# Expose port 7860 (standard for HF Spaces)
EXPOSE 7860

# Start FastAPI app with proper host and port binding
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers"]
