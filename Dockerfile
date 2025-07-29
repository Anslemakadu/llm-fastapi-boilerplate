FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y git

# Create a working directory
WORKDIR /app

# Copy files
COPY requirements.txt .
COPY app.py .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose port
EXPOSE 7860

# Run the app using uvicorn
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
