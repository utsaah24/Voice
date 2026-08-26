import asyncio
import json
import time
from typing import Dict, Set
from fastapi import WebSocket
from enum import Enum
import logging
from pipecat.frames.frames import (
    TTSSpeakFrame
)


# Global state management for concurrent calls
class CallManager:
    def __init__(self):
        # Track active calls per tenant (user_id)
        self.active_calls_per_tenant: Dict[int, Set[str]] = {}
        # Track call start times for timeout management
        self.call_start_times: Dict[str, float] = {}
        # Lock for async-safe operations
        self.lock = asyncio.Lock()
        # Track task IDs per call for debugging and isolation tracking
        self.call_tasks: Dict[str, int] = {}  # call_id -> task_id
    
    async def can_start_call(self, user_id: int, max_concurrent_calls: int = 3) -> bool:
        """Check if tenant can start a new call - async-safe"""
        async with self.lock:
            current_calls = len(self.active_calls_per_tenant.get(user_id, set()))
            return current_calls < max_concurrent_calls
    
    async def register_call(self, user_id: int, call_id: str, task_id: int = None):
        """Register a new active call - async-safe"""
        lock_start = time.time()
        async with self.lock:
            lock_ms = (time.time() - lock_start) * 1000
            if lock_ms > 10:
                logger.info(f"[CALLMGR] 🔐 LOCK_WAIT (register): {lock_ms:.2f}ms")
            
            if user_id not in self.active_calls_per_tenant:
                self.active_calls_per_tenant[user_id] = set()
            self.active_calls_per_tenant[user_id].add(call_id)
            self.call_start_times[call_id] = time.time()
            if task_id:
                self.call_tasks[call_id] = task_id
            logger.info(f"📞 Call {call_id} registered - task: {task_id}")
    
    async def unregister_call(self, user_id: int, call_id: str):
        """Unregister a call when it ends - async-safe"""
        lock_start = time.time()
        async with self.lock:
            lock_ms = (time.time() - lock_start) * 1000
            if lock_ms > 10:
                logger.info(f"[CALLMGR] 🔐 LOCK_WAIT (unregister): {lock_ms:.2f}ms")
            
            if user_id in self.active_calls_per_tenant:
                self.active_calls_per_tenant[user_id].discard(call_id)
                if not self.active_calls_per_tenant[user_id]:
                    del self.active_calls_per_tenant[user_id]
            self.call_start_times.pop(call_id, None)
            task_id = self.call_tasks.pop(call_id, None)
            logger.info(f"📞 Call {call_id} unregistered - task: {task_id}")
    
    async def get_active_calls_count(self, user_id: int) -> int:
        """Get current active calls count for a tenant - async-safe"""
        async with self.lock:
            return len(self.active_calls_per_tenant.get(user_id, set()))
    
    async def get_call_stats(self) -> dict:
        """Get statistics about active calls - async-safe"""
        async with self.lock:
            return {
                "total_calls": sum(len(calls) for calls in self.active_calls_per_tenant.values()),
                "calls_per_tenant": {k: len(v) for k, v in self.active_calls_per_tenant.items()},
                "unique_tasks": len(set(self.call_tasks.values()))
            }

class CallTerminationReason(Enum):
    timeout = "timeout"
    limit_exceeded = "limit_exceeded"
    concurrent_limit = "concurrent_limit"
    subscription_inactive = "subscription_inactive"
    balance_reached = "balance_reached"


_TERMINATION_MESSAGES = {
    CallTerminationReason.timeout: "This call has reached its maximum duration. Goodbye.",
    CallTerminationReason.limit_exceeded: "We are experiencing high call volumes right now. Please try again in a little while. Goodbye.",
    CallTerminationReason.concurrent_limit: "We are experiencing high call volumes right now. Please try again in a little while. Goodbye.",
    CallTerminationReason.subscription_inactive: "Your subscription is currently inactive. Please contact support to reactivate service. Goodbye.",
    CallTerminationReason.balance_reached: "Your account balance limit has been reached. Please top up your balance to continue. Goodbye.",
}


def send_termination_message(reason: "CallTerminationReason") -> str:
    """Return the distinct goodbye phrase for a given call termination reason.

    Used for quota-denied paths (concurrent_limit, subscription_inactive,
    balance_reached), timeout, and hangup paths so callers hear a message
    that matches why the call ended.
    """
    return _TERMINATION_MESSAGES.get(
        reason,
        "We're sorry, we could not continue this call. Goodbye.",
    )
    BALANCE_REACHED="balance_reached"

logger = logging.getLogger(__name__)

async def send_termination_message(websocket: WebSocket, bot_task, reason: CallTerminationReason):
    """Send appropriate termination message based on reason"""
    messages = {
        CallTerminationReason.TIMEOUT: "Your call time has expired. Thank you for using our service. Goodbye!",
        CallTerminationReason.LIMIT_EXCEEDED: "You have exceeded your allocated call minutes for this period. Please upgrade your plan to continue. Goodbye!",
        CallTerminationReason.CONCURRENT_LIMIT: "You have reached the maximum number of concurrent calls allowed. Please try again later. Goodbye!",
        CallTerminationReason.SUBSCRIPTION_INACTIVE: "Your subscription is not active. Please renew your subscription to continue. Goodbye!",
        CallTerminationReason.BALANCE_REACHED: "Your Pay-As-You-Go balance has been exhausted. Please complete payment to continue using the service. Goodbye!"
    }
    
    message = messages.get(reason, "The call has been terminated. Goodbye!")
    
    if bot_task:
        try:
            await bot_task.queue_frame(TTSSpeakFrame(text=message))
            await asyncio.sleep(3)  # Give time for the message to be spoken
        except Exception as e:
            logger.error(f"Error sending termination message: {e}")