"""
Latency Tracking Utility for Voice Pipeline Performance Diagnostics

Provides comprehensive timing measurement tools for identifying bottlenecks
when running parallel calls through the voice pipeline.
"""

import time
import logging
import asyncio
import functools
from contextlib import asynccontextmanager
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import statistics

logger = logging.getLogger(__name__)


@dataclass
class TimingMetric:
    """Single timing measurement"""
    operation: str
    duration_ms: float
    timestamp: float
    call_id: Optional[str] = None
    task_id: Optional[int] = None
    metadata: Dict = field(default_factory=dict)


class LatencyTracker:
    """
    Centralized latency tracking for performance diagnostics
    Thread-safe and async-safe for concurrent operations
    """
    
    def __init__(self):
        self.metrics: List[TimingMetric] = []
        self.lock = asyncio.Lock()
        self._enabled = True
    
    async def record(
        self, 
        operation: str, 
        duration_ms: float, 
        call_id: Optional[str] = None,
        task_id: Optional[int] = None,
        **metadata
    ):
        """Record a timing metric"""
        if not self._enabled:
            return
        
        async with self.lock:
            metric = TimingMetric(
                operation=operation,
                duration_ms=duration_ms,
                timestamp=time.time(),
                call_id=call_id,
                task_id=task_id,
                metadata=metadata
            )
            self.metrics.append(metric)
    
    async def get_stats(self, operation: Optional[str] = None) -> Dict:
        """Get statistical summary of metrics"""
        async with self.lock:
            if operation:
                durations = [m.duration_ms for m in self.metrics if m.operation == operation]
            else:
                durations = [m.duration_ms for m in self.metrics]
            
            if not durations:
                return {}
            
            sorted_durations = sorted(durations)
            return {
                "count": len(durations),
                "min": min(durations),
                "max": max(durations),
                "mean": statistics.mean(durations),
                "median": statistics.median(durations),
                "p95": sorted_durations[int(len(sorted_durations) * 0.95)] if len(sorted_durations) > 0 else 0,
                "p99": sorted_durations[int(len(sorted_durations) * 0.99)] if len(sorted_durations) > 0 else 0,
            }
    
    async def get_all_stats(self) -> Dict:
        """Get stats grouped by operation"""
        async with self.lock:
            operations = set(m.operation for m in self.metrics)
            stats = {}
            for op in operations:
                durations = [m.duration_ms for m in self.metrics if m.operation == op]
                sorted_durations = sorted(durations)
                stats[op] = {
                    "count": len(durations),
                    "min": min(durations),
                    "max": max(durations),
                    "mean": statistics.mean(durations),
                    "median": statistics.median(durations),
                    "p95": sorted_durations[int(len(sorted_durations) * 0.95)] if len(sorted_durations) > 0 else 0,
                    "p99": sorted_durations[int(len(sorted_durations) * 0.99)] if len(sorted_durations) > 0 else 0,
                }
            return stats
    
    async def clear(self):
        """Clear all metrics"""
        async with self.lock:
            self.metrics.clear()


# Global latency tracker instance
_global_tracker = LatencyTracker()


def get_tracker() -> LatencyTracker:
    """Get the global latency tracker instance"""
    return _global_tracker


@asynccontextmanager
async def track_timing(
    operation: str,
    call_id: Optional[str] = None,
    task_id: Optional[int] = None,
    log_result: bool = True,
    threshold_ms: Optional[float] = None,
    **metadata
):
    """
    Async context manager for timing operations
    
    Usage:
        async with track_timing("operation_name", call_id=call_id):
            # ... operation code ...
    
    Args:
        operation: Name of the operation being timed
        call_id: Optional call ID for correlation
        task_id: Optional task ID for correlation
        log_result: Whether to log the timing result
        threshold_ms: Optional threshold - log warning if exceeded
        **metadata: Additional metadata to include
    """
    start_time = time.perf_counter()
    
    try:
        yield
    finally:
        duration_ms = (time.perf_counter() - start_time) * 1000
        
        # Record metric
        await _global_tracker.record(
            operation=operation,
            duration_ms=duration_ms,
            call_id=call_id,
            task_id=task_id,
            **metadata
        )
        
        # Log result
        if log_result:
            prefix = f"[CALL:{call_id}]" if call_id else "[SYSTEM]"
            task_suffix = f" (task:{task_id})" if task_id else ""
            
            # Check threshold
            if threshold_ms and duration_ms > threshold_ms:
                logger.warning(
                    f"{prefix} ⚠️ {operation}: {duration_ms:.2f}ms HIGH LATENCY (threshold: {threshold_ms}ms){task_suffix}"
                )
            else:
                logger.info(
                    f"{prefix} ⏱️ {operation}: {duration_ms:.2f}ms{task_suffix}"
                )


def timeit(operation_name: Optional[str] = None, threshold_ms: Optional[float] = None):
    """
    Decorator for timing async functions
    
    Usage:
        @timeit("my_operation", threshold_ms=500)
        async def my_function(call_id=None):
            # ... function code ...
    """
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            # Try to extract call_id and task_id from kwargs
            call_id = kwargs.get('call_id')
            task_id = kwargs.get('task_id')
            
            op_name = operation_name or func.__name__
            
            async with track_timing(
                operation=op_name,
                call_id=call_id,
                task_id=task_id,
                threshold_ms=threshold_ms
            ):
                return await func(*args, **kwargs)
        
        return wrapper
    return decorator


class CallLatencyLogger:
    """
    Per-call latency logger for detailed timing breakdown
    Provides structured logging with clear visual markers
    """
    
    def __init__(self, call_id: str, task_id: Optional[int] = None):
        self.call_id = call_id
        self.task_id = task_id
        self.start_time = time.perf_counter()
        self.checkpoints: List[tuple] = []
    
    def log(self, marker: str, operation: str, duration_ms: float, **metadata):
        """Log a timing measurement with visual marker"""
        task_suffix = f" (task:{self.task_id})" if self.task_id else ""
        meta_str = " | ".join(f"{k}:{v}" for k, v in metadata.items()) if metadata else ""
        meta_suffix = f" | {meta_str}" if meta_str else ""
        
        # Highlight high latency
        if duration_ms > 1000:  # > 1 second
            logger.warning(
                f"[CALL:{self.call_id}] {marker} {operation}: {duration_ms:.2f}ms ⚠️ HIGH{task_suffix}{meta_suffix}"
            )
        elif duration_ms > 500:  # > 500ms
            logger.warning(
                f"[CALL:{self.call_id}] {marker} {operation}: {duration_ms:.2f}ms{task_suffix}{meta_suffix}"
            )
        else:
            logger.info(
                f"[CALL:{self.call_id}] {marker} {operation}: {duration_ms:.2f}ms{task_suffix}{meta_suffix}"
            )
        
        self.checkpoints.append((operation, duration_ms, metadata))
    
    def log_elapsed(self, marker: str, operation: str, **metadata):
        """Log elapsed time since last checkpoint or start"""
        current_time = time.perf_counter()
        if self.checkpoints:
            # Time since last checkpoint
            last_checkpoint_time = self.start_time + sum(c[1] for c in self.checkpoints) / 1000
            duration_ms = (current_time - last_checkpoint_time) * 1000
        else:
            # Time since start
            duration_ms = (current_time - self.start_time) * 1000
        
        self.log(marker, operation, duration_ms, **metadata)
    
    def log_total(self):
        """Log total elapsed time"""
        total_ms = (time.perf_counter() - self.start_time) * 1000
        task_suffix = f" (task:{self.task_id})" if self.task_id else ""
        logger.info(
            f"[CALL:{self.call_id}] ✅ TOTAL_DURATION: {total_ms:.2f}ms ({total_ms/1000:.2f}s){task_suffix}"
        )
        return total_ms
