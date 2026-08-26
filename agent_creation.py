import asyncio
import json
import threading
import concurrent.futures
from typing import Union
from uuid import uuid4
from datetime import datetime, timezone
from fastapi import (
    FastAPI,
    APIRouter,
    HTTPException,
    Depends,
    Header,
    Request,
    Response,
    Security,
    WebSocket,
    WebSocketDisconnect,
    status
)
from pipecat.frames.frames import TTSSpeakFrame
from fastapi.responses import HTMLResponse
from fastapi.security import OAuth2PasswordBearer
from fastapi.websockets import WebSocketState
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from datetime import datetime

import os
import logging
from dotenv import load_dotenv

logger = logging.getLogger(__name__)
from call_session_management import CallManager, CallTerminationReason, send_termination_message
from latency_tracker import track_timing, CallLatencyLogger, get_tracker

load_dotenv(override=True)
from config import settings

app = FastAPI()
router = APIRouter()

call_manager = CallManager()

ngrok_url = os.getenv("NGROK_URL")
from pipecat_service_simple import run_bot_call_voice

import time

# Semaphore for controlling concurrent task execution
# This provides isolation through async task separation rather than threads
MAX_CONCURRENT_TASKS = 100
call_semaphore = asyncio.Semaphore(MAX_CONCURRENT_TASKS)


@router.post("/call/{session_id}/{tenant_id}")
async def start_call(request: Request, session_id: str, tenant_id: int):
    """
    Simplified start call endpoint with static configuration
    """
    try:
        current_time = datetime.now(timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")
        logger.info(f"Starting call - session_id: {session_id}, tenant_id: {tenant_id}, at {current_time}")

        from clients.main_app_client import MainAppClient

        main_app_client = MainAppClient()
        agent_config = await main_app_client.get_agent_config(session_id)
        max_concurrent_calls = (agent_config or {}).get("max_concurrent", 3)

        # Quota check with Main App before accepting the call (fail closed with reason)
        quota_result = await main_app_client.check_quota(session_id)
        if quota_result and not quota_result.get("allowed", True):
            reason_str = quota_result.get("reason", "concurrent_limit")
            try:
                reason = CallTerminationReason(reason_str)
            except ValueError:
                if reason_str == "subscription_inactive":
                    reason = CallTerminationReason.subscription_inactive
                elif reason_str == "balance_reached":
                    reason = CallTerminationReason.balance_reached
                else:
                    reason = CallTerminationReason.concurrent_limit
            goodbye_text = send_termination_message(reason)
            return HTMLResponse(
                content=f"""<?xml version="1.0" encoding="UTF-8"?>
                <Response>
                  <Say voice="alice">{goodbye_text}</Say>
                  <Hangup/>
                </Response>""",
                media_type="application/xml"
            )

        # Check concurrent call limit (value sourced from Main App agent config)
        call_start_time = time.time()
        call_sid = session_id
        handler = None
        try:
            if not await call_manager.can_start_call(tenant_id, max_concurrent_calls):
                goodbye_text = send_termination_message(CallTerminationReason.concurrent_limit)
        finally:
            duration_seconds = int(time.time() - call_start_time)
            try:
                conversation_history = handler.get_conversation_history() if handler else []
                await main_app_client.save_conversation_batch(session_id, conversation_history)
                await main_app_client.notify_call_complete(session_id, call_sid, duration_seconds)
            except Exception as notify_err:
                logger.error(f"Failed to notify call complete for session {session_id}: {notify_err}")
            return HTMLResponse(
                content=f"""<?xml version="1.0" encoding="UTF-8"?>
                <Response>
                  <Say voice="alice">{goodbye_text}</Say>
                  <Hangup/>
                </Response>""",
                media_type="application/xml"
            )

        # Construct WebSocket URL with proper router prefix
        logger.info(f"ngrok_url: {ngrok_url}")
        stream_url = f"wss://{ngrok_url}/api/v1/agent/call-chat/{session_id}/{tenant_id}"

        xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
        <Response>
          <Connect>
            <Stream url="{stream_url}"></Stream>
          </Connect>
        </Response>"""

        return HTMLResponse(content=xml_content, media_type="application/xml")
    
    except Exception as e:
        logger.error(f"Error starting call: {str(e)}")
        return HTMLResponse(
            content="""<?xml version="1.0" encoding="UTF-8"?>
            <Response>
              <Say voice="alice">We could not connect your call this time. Please try again shortly.</Say>
              <Hangup/>
            </Response>""",
            media_type="application/xml"
        )

@router.websocket("/call-chat/{session_id}/{tenant_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    session_id: str,
    tenant_id: int,
):
    """
    Session-aware call routing: session_id is threaded into every MainAppClient
    call (get_agent_config, check_quota, execute_tool, save_conversation_batch,
    notify_call_complete) across the full call lifecycle.
    WebSocket endpoint with complete resource isolation per call.
    Each call runs as an independent async task with isolated resources.
    """
    call_id = None
    is_terminating = False
    timeout_task = None
    runner_task = None
    bot_task = None
    start_time = None
    task_id = id(asyncio.current_task())  # Unique task identifier
    call_latency_logger = None
    handler_start = time.time()
    
    # Track semaphore wait time
    semaphore_wait_start = time.time()
    active_count = await call_manager.get_call_stats()
    total_active = active_count.get("total_calls", 0)
    
    # Acquire semaphore to limit concurrent calls
    async with call_semaphore:
        semaphore_wait_ms = (time.time() - semaphore_wait_start) * 1000
        logger.info(f"🔐 SEMAPHORE_WAIT: {semaphore_wait_ms:.2f}ms | Active: {total_active}/{MAX_CONCURRENT_TASKS} | task_id: {task_id}, tenant: {tenant_id}")

        try:
            # WebSocket acceptance timing
            ws_accept_start = time.time()
            await websocket.accept()
            ws_accept_ms = (time.time() - ws_accept_start) * 1000
            logger.info(f"🤝 WS_ACCEPT: {ws_accept_ms:.2f}ms | task: {task_id}")
            
            # Get initial data from websocket
            data_recv_start = time.time()
            start_data = websocket.iter_text()
            await start_data.__anext__()  # Skip first message
            call_data = json.loads(await start_data.__anext__())
            stream_sid = call_data["start"]["streamSid"]
            call_id = call_data["start"]["callSid"]
            data_recv_ms = (time.time() - data_recv_start) * 1000
            logger.info(f"📥 WS_DATA_RECV: {data_recv_ms:.2f}ms | call: {call_id}")
            
            # Initialize call latency logger
            call_latency_logger = CallLatencyLogger(call_id, task_id)
            
            # Static configuration - no DB calls
            MAX_CONCURRENT_CALLS = settings.MAX_CONCURRENT_CALLS
            MAX_CALL_DURATION_MINUTES = settings.MAX_CALL_DURATION_MINUTES  # settings.MAX_CALL_DURATION_MINUTES minutes default
            
            # Check concurrent call limit
            if not await call_manager.can_start_call(tenant_id, MAX_CONCURRENT_CALLS):
                logger.warning(f"Concurrent call limit exceeded for tenant {tenant_id}")
                await websocket.close()
                return
            
            # Register the call with task ID for tracking - with timing
            reg_start = time.time()
            await call_manager.register_call(tenant_id, call_id, task_id)
            reg_ms = (time.time() - reg_start) * 1000
            call_latency_logger.log("📝", "CALL_REGISTER", reg_ms)
            
            start_time = time.time()
            logger.info(f"🚀 Starting call - tenant: {tenant_id}, session: {session_id}, timeout: {MAX_CALL_DURATION_MINUTES}min, task: {task_id}")
            
            async def terminate_after_timeout():
                nonlocal is_terminating
                
                try:
                    # Convert minutes to seconds for asyncio.sleep
                    await asyncio.sleep(MAX_CALL_DURATION_MINUTES * 60)
                    
                    if is_terminating:
                        return
                    
                    is_terminating = True
                    if websocket.client_state != WebSocketState.DISCONNECTED:
                        logger.info(f"Call terminated after {MAX_CALL_DURATION_MINUTES} minutes for tenant {tenant_id}")
                        
                except asyncio.CancelledError:
                    logger.debug("Timeout task was cancelled")
                    raise
                except Exception as e:
                    logger.error(f"Error in timeout termination: {e}")
            
            # Start the bot with static config - with timing
            init_start = time.time()
            result = await run_bot_call_voice(
                websocket_client=websocket,
                tenant_id=tenant_id,
                stream_sid=stream_sid,
                session_id=session_id,
                call_id=call_id
            )
            init_ms = (time.time() - init_start) * 1000
            call_latency_logger.log("🚀", "PIPELINE_INIT", init_ms)
            
            # Handle case where run_bot_call_voice returns None due to error
            if result is None:
                logger.error("Failed to initialize voice bot - run_bot_call_voice returned None")
                await websocket.close(code=1011, reason="Bot initialization failed")
                return
            
            bot_task, runner = result

            # Track pipeline run time
            run_start = time.time()
            runner_task = asyncio.create_task(runner.run(bot_task))
            timeout_task = asyncio.create_task(terminate_after_timeout())
            
            # Wait for either the call to complete or timeout
            done, pending = await asyncio.wait(
                [runner_task, timeout_task], 
                return_when=asyncio.FIRST_COMPLETED
            )
            run_ms = (time.time() - run_start) * 1000
            call_latency_logger.log("⏱️", "PIPELINE_RUN", run_ms)
            
            # Cancel pending tasks
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception as e:
                    logger.error(f"Error canceling pending task: {e}")
            
        except Exception as e:
            logger.error(f"Error in websocket for tenant {tenant_id}: {str(e)}")
            
        finally:
            try:
                duration = time.time() - handler_start
                _notify_client = MainAppClient()
                await _notify_client.notify_call_complete(session_id, call_id, duration)
            except Exception as notify_err:
                logger.error(f"notify_call_complete failed: {notify_err}")
            # Set termination flag
            is_terminating = True
            
            # Cancel and cleanup tasks
            if timeout_task and not timeout_task.done():
                try:
                    timeout_task.cancel()
                    try:
                        await timeout_task
                    except asyncio.CancelledError:
                        pass
                except Exception as e:
                    logger.error(f"Error canceling timeout task: {e}")
            
            if runner_task and not runner_task.done():
                try:
                    runner_task.cancel()
                    try:
                        await runner_task
                    except asyncio.CancelledError:
                        pass
                except Exception as e:
                    logger.error(f"Error canceling runner task: {e}")
            
            # bot_task is a PipelineTask, not an asyncio.Task - handle separately
            if bot_task:
                try:
                    await bot_task.cancel()  # PipelineTask.cancel() is awaitable
                    await asyncio.sleep(0.5)
                except Exception as e:
                    logger.error(f"Error canceling bot task: {e}")
            
            # Unregister the call
            if call_id:
                try:
                    unreg_start = time.time()
                    await call_manager.unregister_call(tenant_id, call_id)
                    unreg_ms = (time.time() - unreg_start) * 1000
                    if call_latency_logger:
                        call_latency_logger.log("🗑️", "CALL_UNREGISTER", unreg_ms)
                except Exception as e:
                    logger.error(f"Error unregistering call: {e}")
            
            # Close websocket if still connected
            if websocket.client_state == WebSocketState.CONNECTED:
                try:
                    await websocket.close()
                except Exception as e:
                    logger.error(f"Error closing websocket: {e}")
            
            # Log total duration
            total_duration = time.time() - handler_start
            active_stats = await call_manager.get_call_stats()
            remaining_active = active_stats.get("total_calls", 0)
            logger.info(f"✅ CALL_COMPLETE: {total_duration:.2f}s | Remaining active: {remaining_active} | task_id: {task_id}, tenant: {tenant_id}")
            
            if call_latency_logger:
                call_latency_logger.log_total()





@router.get("/call-stats/{tenant_id}")
async def get_call_stats(request: Request, tenant_id: int):
    """Get current call statistics for a user with thread isolation info"""
    active_calls = await call_manager.get_active_calls_count(tenant_id)
    
    return {
        "user_id": tenant_id,
        "active_calls": active_calls,
        "max_concurrent_calls": 3000,
        "max_call_duration_allocated_minutes": 30,
    }


@router.get("/system-stats")
async def get_system_stats(request: Request):
    """Get system-wide statistics including task isolation metrics"""
    stats = await call_manager.get_call_stats()
    
    return {
        "total_active_calls": stats["total_calls"],
        "calls_per_tenant": stats["calls_per_tenant"],
        "unique_tasks": stats["unique_tasks"],
        "max_concurrent_tasks": MAX_CONCURRENT_TASKS,
        "isolation_mode": "async_task_isolation",
        "description": "Each call runs as an isolated async task with dedicated resources (pipeline, handlers, sessions)"
    }


