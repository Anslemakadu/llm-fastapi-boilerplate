# Use an official lightweight Python image
FROM python:3.10-slim

# Set environment vars
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set cache to /tmp (writable in HF Spaces)
ENV TRANSFORMERS_CACHE=/tmp/hf_cache
ENV HF_HOME=/tmp/hf_home

# Set working directory
WORKDIR /code

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy entire app into container
COPY . .

# Expose port 7860 for the web server
EXPOSE 7860

# Command to run your app (change if your file isn’t app.py)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
