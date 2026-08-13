"""
Prometheus Metrics Handler for Voice Pipeline Microservice
"""
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST, CollectorRegistry
from fastapi import Response
import time
import psutil
import os

# Create custom registry
REGISTRY = CollectorRegistry()

# HTTP Request metrics
VOICE_HTTP_REQUESTS_TOTAL = Counter(
    'voice_http_requests_total',
    'Total HTTP requests for voice pipeline',
    ['method', 'handler', 'status'],
    registry=REGISTRY
)

VOICE_HTTP_REQUEST_DURATION_SECONDS = Histogram(
    'voice_http_request_duration_seconds',
    'HTTP request duration in seconds',
    ['method', 'handler'],
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, float('inf')),
    registry=REGISTRY
)

VOICE_HTTP_REQUEST_DURATION_HIGHR_SECONDS = Histogram(
    'voice_http_request_duration_highr_seconds',
    'HTTP request duration with high resolution buckets',
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, float('inf')),
    registry=REGISTRY
)

# Voice-specific metrics
VOICE_ACTIVE_CALLS = Gauge(
    'voice_active_calls',
    'Number of active voice calls',
    registry=REGISTRY
)

VOICE_WEBSOCKET_CONNECTIONS = Gauge(
    'voice_websocket_connections',
    'Number of active WebSocket connections',
    registry=REGISTRY
)

VOICE_ERRORS_TOTAL = Counter(
    'voice_errors_total',
    'Total errors',
    ['error_type'],
    registry=REGISTRY
)

# System metrics
VOICE_CPU_USAGE_PERCENT = Gauge(
    'voice_cpu_usage_percent',
    'CPU usage percentage',
    registry=REGISTRY
)

VOICE_MEMORY_USAGE_BYTES = Gauge(
    'voice_memory_usage_bytes',
    'Memory usage in bytes',
    registry=REGISTRY
)

VOICE_MEMORY_USAGE_PERCENT = Gauge(
    'voice_memory_usage_percent',
    'Memory usage percentage',
    registry=REGISTRY
)

VOICE_PROCESS_INFO = Gauge(
    'voice_process_info',
    'Process information',
    ['version', 'pod_name', 'namespace'],
    registry=REGISTRY
)

def update_system_metrics():
    """Update system resource metrics"""
    try:
        cpu_percent = psutil.cpu_percent(interval=0.1)
        VOICE_CPU_USAGE_PERCENT.set(cpu_percent)
        
        memory = psutil.virtual_memory()
        VOICE_MEMORY_USAGE_BYTES.set(memory.used)
        VOICE_MEMORY_USAGE_PERCENT.set(memory.percent)
    except Exception as e:
        print(f"Error updating system metrics: {e}")

def set_process_info(version="1.0.0"):
    """Set process information"""
    pod_name = os.getenv('POD_NAME', 'unknown')
    namespace = os.getenv('POD_NAMESPACE', 'dev')
    VOICE_PROCESS_INFO.labels(
        version=version,
        pod_name=pod_name,
        namespace=namespace
    ).set(1)

async def metrics_endpoint():
    """Metrics endpoint handler"""
    update_system_metrics()
    return Response(
        content=generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST
    )

class MetricsMiddleware:
    """Middleware to track HTTP requests"""
    
    def __init__(self, app):
        self.app = app
    
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        
        method = scope["method"]
        path = scope["path"]
        handler = self._get_handler(path)
        start_time = time.time()
        status_code = 200
        
        async def send_wrapper(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)
        
        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration = time.time() - start_time
            
            VOICE_HTTP_REQUESTS_TOTAL.labels(
                method=method,
                handler=handler,
                status=status_code
            ).inc()
            
            VOICE_HTTP_REQUEST_DURATION_SECONDS.labels(
                method=method,
                handler=handler
            ).observe(duration)
            
            VOICE_HTTP_REQUEST_DURATION_HIGHR_SECONDS.observe(duration)
    
    def _get_handler(self, path):
        """Map path to handler name"""
        if path == "/metrics":
            return "/metrics"
        elif path == "/" or path == "/health":
            return "/"
        elif path.startswith("/api/v1/agent"):
            return "/api/v1/agent"
        else:
            return "none"

def track_error(error_type: str):
    """Track errors"""
    VOICE_ERRORS_TOTAL.labels(error_type=error_type).inc()

def track_call_start():
    """Track call start"""
    VOICE_ACTIVE_CALLS.inc()

def track_call_end():
    """Track call end"""
    VOICE_ACTIVE_CALLS.dec()

def track_websocket_connect():
    """Track WebSocket connection"""
    VOICE_WEBSOCKET_CONNECTIONS.inc()

def track_websocket_disconnect():
    """Track WebSocket disconnection"""
    VOICE_WEBSOCKET_CONNECTIONS.dec()

# Initialize
set_process_info()