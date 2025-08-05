# Use an official lightweight Python image
FROM python:3.10-slim

# Set environment vars
ENV PYTHONDONTWRITEBYTECODE=1  
ENV PYTHONUNBUFFERED=1

# Hugging Face Spaces FastAPI runtime label
LABEL huggingface_hub.type="fastapi"

# Set cache to /tmp (writable in HF Spaces)
ENV TRANSFORMERS_CACHE=/tmp/hf_cache
ENV HF_HOME=/tmp/hf_home

# Set working directory
WORKDIR /code

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -f https://download.pytorch.org/whl/cpu/torch_stable.html

# Copy entire app into container
COPY . .

# Force model download at build time
RUN python -c "from transformers import pipeline; pipeline('text-generation', model='gpt2')"

# Expose port 7860
EXPOSE 7860

# Start FastAPI app with proper host and port binding
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers"]
