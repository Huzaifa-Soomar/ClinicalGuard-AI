# Dockerfile
# ============================================================
# ClinicalGuard AI — Docker image for Google Cloud Run
#
# Build: docker build -t clinicalguard-api .
# Run:   docker run -p 8000:8000 --env-file .env clinicalguard-api
# ============================================================

# Use official slim Python 3.11 image as base
FROM python:3.11-slim

# Metadata
LABEL maintainer="ClinicalGuard AI Team"
LABEL description="ClinicalGuard AI — Clinical AI Safety Monitor"
LABEL version="1.0.0"

# Set working directory
WORKDIR /app

# Install system dependencies needed for some Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (Docker layer caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY agent/     ./agent/
COPY mock_data/ ./mock_data/
COPY api/       ./api/

# Cloud Run requires the app to listen on PORT env var (default 8080)
# We override in our server.py but keep this as documentation
ENV API_PORT=8080
ENV API_HOST=0.0.0.0

# Expose port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Run the FastAPI server
# Cloud Run sets PORT env var; uvicorn picks it up via --port $PORT
CMD uvicorn api.server:app \
    --host $API_HOST \
    --port $API_PORT \
    --workers 1 \
    --log-level info
