"""
Main Application Entry Point for Voice Pipeline Microservice
"""

import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


from metrics_handler import (
    metrics_endpoint,
    MetricsMiddleware,
    set_process_info,
    track_error
)



@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown"""
    # Startup
    logger.info("🚀 Voice Pipeline Microservice starting up...")
    logger.info(f"Environment: {os.getenv('ENVIRONMENT', 'development')}")
    logger.info(f"NGROK URL: {os.getenv('NGROK_URL', 'not configured')}")
    logger.info("✅ Voice Pipeline Microservice ready!")
    
    set_process_info(version="1.0.0")
    yield
    
    # Shutdown
    logger.info("👋 Voice Pipeline Microservice shutting down...")


# Import router from agent_creation
from agent_creation import router as agent_router

# Create FastAPI application with lifespan
app = FastAPI(
    title="Voice Pipeline Microservice",
    description="AI-powered voice agent microservice with Pipecat, Twilio integration, and real-time voice processing",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure based on your requirements
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.add_middleware(MetricsMiddleware)

# Include routers
app.include_router(agent_router, prefix="/api/v1/agent", tags=["Voice Agent"])


# Prometheus metrics endpoint
@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """
    Prometheus metrics endpoint
    Returns metrics in Prometheus exposition format
    """
    return await metrics_endpoint()

# Health check endpoint
@app.get("/", tags=["Health"])
async def root():
    """Root endpoint - health check"""
    return {
        "status": "healthy",
        "service": "Voice Pipeline Microservice",
        "version": "1.0.0"
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Detailed health check endpoint"""
    return {
        "status": "healthy",
        "service": "Voice Pipeline Microservice",
        "version": "1.0.0",
        "environment": os.getenv("ENVIRONMENT", "development"),
        "ngrok_url": os.getenv("NGROK_URL", "not configured"),
        "metrics_endpoint": "/metrics"
    }

# Exception handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    
    track_error(type(exc).__name__)

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": str(exc)
        }
    )

if __name__ == "__main__":
    import uvicorn
    
    # Get configuration from environment
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    reload = os.getenv("RELOAD", "false").lower() == "true"
    
    logger.info(f"Starting server on {host}:{port}")
    
    uvicorn.run(
        "app:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )

