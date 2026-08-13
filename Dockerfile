# Use Python 3.11 slim image as base
FROM python:3.11-slim
 
# Set working directory
WORKDIR /app
 
# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
 
 
# Copy requirements file
COPY requirements.txt .
 
# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt
 
# Copy application code
COPY *.py /app/
COPY main_code/ /app/main_code/
# Copy .env into image (this bakes the file into the image/layers; avoid if it contains secrets)
COPY .env /app/
 
# Create non-root user for security
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app
 
# Switch to non-root user
USER appuser
 
# Expose port (default 8000)
EXPOSE 8000
 
# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')" || exit 1
 
# Run the application
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]