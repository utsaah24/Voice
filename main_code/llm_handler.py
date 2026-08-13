import asyncio
from functools import partial, wraps
import json
import os
import sys
import re
import time
import traceback
from io import StringIO

import aiohttp
from dotenv import load_dotenv
from App.routes.agent.filler_messages import FILLER_MESSAGES
from App.routes.agent.voice_agent_tools import hangup_voice_call, collect_travel_booking_info, transfer_to_number
from App.routes.tools.tools_base_model import AutoServiceBookingToolStoringInExcel
from App.services.search_services import (
    insert_conversation_history,
)

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    StartFrame,
    StartInterruptionFrame,
    TextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    EndTaskFrame
)
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection


load_dotenv(override=True)
from App.routes.agent.voice_agent_log_config import voice_agent_logger as logger


def resilient_handler(fallback_response: str = "I'm experiencing technical difficulties. Please try again."):
    """Decorator to add error boundaries around critical methods"""
    def decorator(func):
        @wraps(func)
        async def async_wrapper(self, *args, **kwargs):
            try:
                return await func(self, *args, **kwargs)
            except asyncio.CancelledError:
                logger.info(f"{func.__name__} was cancelled")
                raise
            except aiohttp.ClientError as e:
                logger.error(f"Network error in {func.__name__}: {str(e)}")
                if hasattr(self, 'push_frame'):
                    await self.push_frame(TextFrame(text="I'm experiencing network connectivity issues. Please try again."))
                return None
            except json.JSONDecodeError as e:
                logger.error(f"JSON parsing error in {func.__name__}: {str(e)}")
                if hasattr(self, 'push_frame'):
                    await self.push_frame(TextFrame(text="I received an invalid response. Please try rephrasing."))
                return None
            except Exception as e:
                logger.error(f"Unexpected error in {func.__name__}: {str(e)}", exc_info=True)
                if hasattr(self, 'push_frame'):
                    await self.push_frame(TextFrame(text=fallback_response))
                return None

        @wraps(func)
        def sync_wrapper(self, *args, **kwargs):
            try:
                return func(self, *args, **kwargs)
            except Exception as e:
                logger.error(f"Unexpected error in {func.__name__}: {str(e)}", exc_info=True)
                if hasattr(self, 'push_frame'):
                    # Can't await in sync context, log the error
                    logger.error(f"Cannot send error message to user in sync context")
                return None

        return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
    return decorator
from App.routes.tools.tools import send_email, send_email_tool
from App.routes.tools.salesforce_case_creation_tool import generate_salesforce_case_ticket, salesforce_ticket_tool
from App.routes.tools.google_excel_sheet_tool import (
    store_data_to_google_sheet_tool,
    book_test_drive,
    book_test_drive_tool,
    book_service_appointment,
    book_service_appointment_tool,
    reschedule_booking,
    reschedule_booking_tool
)
from App.routes.agent.voice_agent_tools import (
    hangup_voice_call,
    transfer_to_agent_voice,
    transfer_to_agent_voice_tool,
    hangup_voice_call_tool,
    collect_travel_booking_info,
    collect_travel_booking_info_tool,
    transfer_to_number_voice_tool
)
from App.routes.chat_agent.chat_agent_chat_service import retrieve_relevant_context
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException, Request
from fastapi.responses import Response
from urllib.parse import urlencode
import json
import base64
from groq import Groq


class VLMLLMHandler(FrameProcessor):
    # Configuration constants
    MAX_CONVERSATION_HISTORY = 50  # Maximum number of messages to keep
    MAX_TRANSCRIPTION_BUFFER = 20  # Maximum transcription entries to buffer

    # Timing configuration
    FILLER_MESSAGE_INTERVAL = 6.0  # Seconds between filler messages (back to original timing)
    FILLER_INITIAL_DELAY = 6.0  # Delay loop so it doesn't send right after the immediate filler
    FILLER_MIN_RUNTIME = 0.5  # Ensure fillers are audible for at least 500ms before stopping
    AGENT_TRANSFER_DELAY = 3.0  # Delay before transferring to agent
    HANGUP_DELAY = 2.0  # Delay before hanging up call
    TRANSCRIPTION_TIMEOUT = 0.05  # Timeout for transcription processing

    def __init__(
        self,
        system_message,
        db_session,
        user_id,
        call_id,
        session_id,
        language,
        initial_message,
        agent_type,
        agent_name,
        llm_engine,
        enabled_tools=None,
        kb_name=None,
        groq_client = None,
        is_ui_mode=False,  # UI-optimized buffering mode
        call_log_manager=None  # Call logging manager
    ):
        super().__init__()
        self.transcription = []
        self.current_transcription = []
        self.user_stopped = False
        self.conversation_history = [initial_message]
        self.is_ui_mode = is_ui_mode  # Store UI mode flag
        # Throttle verbose deduplication logs
        self._skip_count = 0  # Track skipped duplicates for logging throttling
        logger.info(f"LLM Handler initialized with UI mode: {self.is_ui_mode}")
        
        # TTS queue disabled - sending directly to TTS for faster response
        self._processing_lock = asyncio.Lock()
        self._speech_state_lock = asyncio.Lock()  # Lock for speech state changes
        # Use asyncio.Lock for async-safe coordination
        self._coordination_lock = asyncio.Lock()  # Async-safe lock for coordinated operations
        self._current_task = None
        # Direct TTS sending for faster response times
        self._streaming_task = None  # Track streaming task for interruption
        self.system_message = system_message
        self.kb_name = kb_name
        self.language = language
        self.db_session = db_session
        self.user_id = user_id
        self.enabled_tools = enabled_tools
        self.call_id = call_id
        self.session_id = session_id
        self.agent_type = agent_type
        self.agent_name=agent_name
        self.llm_engine = llm_engine
        self.is_speaking = False
        self._welcome_message_playing = False  # Track welcome message state to mute input
        self._welcome_message_complete = False  # Track if welcome has finished
        self.interrupted_message = ""
        self.is_user_speaking = False
        self._transcription_timeout_task = None
        self._should_stop_streaming = False  # Flag to stop streaming on interruption
        self.groq_client = groq_client
        
        # Filler message attributes
        self._filler_done = True
        self._filler_task = None
        self._filler_paused = False
        self._filler_message_index = 0
        self._filler_started_ts = 0.0  # Track when filler started to ensure minimum audibility
        self._last_filler_message = ""  # Track last filler to avoid repeats

        # Call state management - ensure clean state for each call

        # Conversation history buffer for batch insert at call end
        self._conversation_buffer = []
        self._call_start_time = None
        self._is_call_active = False
        
        # RAG cache for call session - avoid repeated searches for same query
        self._rag_cache = {}  # {query_hash: (result, timestamp)}
        
        # Call logging manager
        self.call_log_manager = call_log_manager
    
    def get_conversation_summary(self) -> dict:
        """Get conversation summary for call logging"""
        try:
            # Count different types of events
            event_counts = {}
            tool_calls = []
            rag_queries = 0
            
            # Analyze conversation history
            for entry in self.conversation_history:
                if isinstance(entry, dict):
                    role = entry.get("role", "")
                    content = entry.get("content", "")
                    
                    if role == "user":
                        # All user queries now use RAG by default
                        rag_queries += 1
                    
                    elif role == "assistant":
                        # Check for tool calls in assistant responses
                        if "function_call" in entry:
                            tool_calls.append(entry["function_call"].get("name", "unknown"))
            
            return {
                "total_conversation_entries": len(self.conversation_history),
                "rag_queries_count": rag_queries,
                "tool_calls_used": list(set(tool_calls)),
                "unique_tools_count": len(set(tool_calls)),
                "rag_cache_hits": len(self._rag_cache),
                "language": self.language,
                "agent_type": self.agent_type
            }
        except Exception as e:
            logger.error(f"Error generating conversation summary: {e}")
            return {"error": str(e)}

    def start_new_call(self, call_id: str, session_id: str):
        """Initialize a new call session with clean state"""
        logger.info(f"Starting new call: {call_id} for session: {session_id}")

        # Reset all call-specific state
        self.call_id = call_id
        self.session_id = session_id
        self._call_start_time = asyncio.get_event_loop().time()
        self._is_call_active = True

        # Clear conversation history and start fresh
        # Keep only the system message if present
        system_msg = None
        if self.conversation_history and len(self.conversation_history) > 0:
            first_msg = self.conversation_history[0]
            if first_msg.get("role") == "system":
                system_msg = first_msg

        # Clear conversation buffer for new call
        self._conversation_buffer = []

        # Reset conversation history to clean state
        self.conversation_history = [system_msg] if system_msg else []
        self.transcription = []
        self.current_transcription = []
        self.user_stopped = False
        self.is_speaking = False
        self.interrupted_message = ""
        self._rag_cache = {}  # Clear RAG cache for new call
        self._filler_done = False
        self._filler_task = None
        self._filler_paused = False
        self.is_user_speaking = False
        self._transcription_timeout_task = None
        self._filler_message_index = 0

        # Cancel any existing tasks
        if self._current_task and not self._current_task.done():
            self._current_task.cancel()

        logger.info(f"Call {call_id} initialized with clean state")
        # Reset main response flag for new call
        self._main_response_started = False

    def _is_likely_rag_query(self, user_content: str) -> bool:
        """Detect if query likely needs RAG based on keywords and patterns"""
        if not user_content or not user_content.strip():
            return False
            
        user_content_lower = user_content.lower().strip()
        content_length = len(user_content.strip())
        
        # RAG-indicating keywords (excluding very short ones)
        rag_keywords = [
            "tell me", "explain", "information", "details", "about",
            "find", "search", "look up", "check", "retrieve", "get information",
            "can you", "do you know", "help me", "show me", "give me",
            "need help", "want to", "looking for", "interested in"
        ]
        
        # Check for RAG keywords
        has_rag_keywords = any(keyword in user_content_lower for keyword in rag_keywords)
        
        # Check for "what" and "how" but only if substantial (>10 chars)
        has_what_how = ("what" in user_content_lower or "how" in user_content_lower) and content_length > 10
        
        # Check for question patterns
        is_question = user_content.strip().endswith('?')
        
        # Check for longer queries (more likely to need RAG)
        is_substantial_query = content_length > 10
        
        # Check for intent keywords that suggest need for information
        intent_keywords = ["buy", "purchase", "account", "support", "service", "product"]
        has_intent_keywords = any(keyword in user_content_lower for keyword in intent_keywords) and content_length > 15
        
        # RAG likely if: has specific keywords OR has what/how with substantial length OR (is question AND substantial) OR has intent keywords
        return has_rag_keywords or has_what_how or (is_question and is_substantial_query) or has_intent_keywords

    async def _process_tts_queue(self):
        """Process TTS queue to prevent voice overlap"""
        while True:
            try:
                # Wait for TTS frame in queue
                tts_frame = await self._tts_queue.get()
                
                if tts_frame is None:  # Shutdown signal
                    break
                
                # Send TTS frame
                await self.push_frame(tts_frame)
                
                # Minimal delay to prevent overwhelming TTS
                await asyncio.sleep(0.05)  # 50ms delay for both modes
                
                # Mark task as done
                self._tts_queue.task_done()
                
            except Exception as e:
                logger.error(f"Error in TTS queue processor: {e}")
                await asyncio.sleep(0.1)

    async def _queue_tts_frame(self, text: str):
        """Queue TTS frame for processing"""
        try:
            tts_frame = TextFrame(text=text)
            await self._tts_queue.put(tts_frame)
            logger.debug(f"Queued TTS frame: {text[:50]}...")
        except Exception as e:
            logger.error(f"Error queuing TTS frame: {e}")

    async def end_call(self):
        """Mark the current call as ended and batch insert conversation history"""
        logger.info(f"🔍 DEBUG: VLMLLMHandler.end_call() method entered for call {self.call_id}")
        logger.info(f"🔍 DEBUG: Call active status: {self._is_call_active}")
        if self._is_call_active:
            self._is_call_active = False
            call_duration = asyncio.get_event_loop().time() - (self._call_start_time or 0)
            logger.info(f"Call {self.call_id} ended after {call_duration:.2f} seconds")

            # Preserve conversation buffer for voice summary before clearing it
            conversation_buffer_copy = self._conversation_buffer.copy() if self._conversation_buffer else []
            logger.info(f"🔍 DEBUG: Conversation buffer copied for voice summary - {len(conversation_buffer_copy)} entries")

            # Batch insert all conversation history at once
            if self._conversation_buffer:
                try:
                    logger.info(f"Batch inserting {len(self._conversation_buffer)} conversation entries")
                    start_time = time.time()

                    for entry in self._conversation_buffer:
                        await insert_conversation_history(**entry)

                    logger.info(f"Batch conversation insert took {(time.time() - start_time) * 1000:.2f}ms for {len(self._conversation_buffer)} entries")
                    self._conversation_buffer.clear()
                except Exception as e:
                    logger.error(f"Error in batch conversation insert: {str(e)}")

            # Cleanup any remaining tasks properly with comprehensive cleanup
            logger.info(f"Starting task cleanup for call {self.call_id}...")
            await self._cleanup_tasks()
            logger.info(f"Task cleanup completed for call {self.call_id}")

            # Trigger voice call summary generation (ALWAYS run this regardless of previous errors)
            logger.info(f"About to trigger voice call summary for call {self.call_id}...")
            try:
                logger.info(f"Triggering voice call summary for call {self.call_id}...")
                await self._trigger_voice_call_summary(call_duration, conversation_buffer_copy)
                logger.info(f"Voice call summary trigger completed for call {self.call_id}")
            except Exception as e:
                logger.error(f"Error triggering voice call summary: {e}")
                # Log the full traceback for debugging
                import traceback
                logger.error(f"Voice summary traceback: {traceback.format_exc()}")
        else:
            logger.info(f"🔍 DEBUG: Call {self.call_id} was not active, skipping end_call processing")

    async def _cleanup_tasks(self):
        """Properly cleanup all running tasks"""
        tasks_to_cleanup = []

        if self._current_task and not self._current_task.done():
            tasks_to_cleanup.append(("current_task", self._current_task))

        if self._streaming_task and not self._streaming_task.done():
            tasks_to_cleanup.append(("streaming_task", self._streaming_task))

        if self._transcription_timeout_task and not self._transcription_timeout_task.done():
            tasks_to_cleanup.append(("transcription_timeout_task", self._transcription_timeout_task))

        if self._filler_task and not self._filler_task.done():
            tasks_to_cleanup.append(("filler_task", self._filler_task))

        # Cancel all tasks
        for task_name, task in tasks_to_cleanup:
            task.cancel()
            logger.debug(f"Cancelled {task_name}")

        # Wait for all tasks to complete cancellation
        for task_name, task in tasks_to_cleanup:
            try:
                await task
            except asyncio.CancelledError:
                logger.debug(f"{task_name} cancelled successfully")
            except Exception as e:
                logger.warning(f"Error during {task_name} cleanup: {str(e)}")

        # Reset task references
        self._current_task = None
        self._streaming_task = None
        self._transcription_timeout_task = None
        self._filler_task = None

    async def _trigger_voice_call_summary(self, call_duration_seconds: float, conversation_buffer: list = None):
        """Trigger voice call summary generation with call metadata"""
        try:
            # Use provided conversation buffer or fall back to instance buffer
            buffer_to_use = conversation_buffer or self._conversation_buffer
            logger.info(f"Voice summary using buffer with {len(buffer_to_use)} entries")

            # Extract conversation transcript from conversation buffer
            conversation_transcript = []
            for entry in buffer_to_use:
                # Each entry in buffer contains conversation data with fields: user_question, ai_agent_ans
                if 'user_question' in entry and 'ai_agent_ans' in entry:
                    conversation_transcript.append({"role": "user", "content": entry['user_question']})
                    conversation_transcript.append({"role": "assistant", "content": entry['ai_agent_ans']})

            logger.info(f"Extracted {len(conversation_transcript)} conversation messages for voice summary")

            # If conversation_buffer is empty, fall back to conversation_history
            if not conversation_transcript and hasattr(self, 'conversation_history'):
                conversation_transcript = self.conversation_history.copy()

            # Prepare call metadata
            from App.routes.tools.voice_summary_service import trigger_voice_call_summary, VoiceCallMetadata
            from datetime import datetime

            call_metadata = VoiceCallMetadata(
                call_sid=self.call_id,
                tenant_id=self.user_id,  # Using user_id as tenant_id for now
                caller_phone=getattr(self, 'caller_phone', None),
                duration_seconds=int(call_duration_seconds),
                call_start_time=datetime.fromtimestamp(self._call_start_time) if self._call_start_time else None,
                call_end_time=datetime.now(),
                call_quality="unknown",  # Could be enhanced with actual quality metrics
                conversation_transcript=conversation_transcript,
                tools_used=getattr(self, 'tools_used', []),
                call_outcome="completed"  # Could be enhanced based on actual call outcome
            )

            # Trigger summary generation asynchronously (with delay)
            import asyncio
            asyncio.create_task(trigger_voice_call_summary(call_metadata, delay_minutes=2))
            logger.info(f"Voice call summary triggered for call {self.call_id}")

        except Exception as e:
            logger.error(f"Error preparing voice call summary metadata: {e}")

    def _trim_conversation_history(self):
        """Trim conversation history to prevent memory bloat"""
        if len(self.conversation_history) > self.MAX_CONVERSATION_HISTORY:
            # Keep the first message (initial message) and recent messages
            initial_message = self.conversation_history[0]
            recent_messages = self.conversation_history[-(self.MAX_CONVERSATION_HISTORY - 1):]
            self.conversation_history = [initial_message] + recent_messages
            logger.info(f"Trimmed conversation history to {len(self.conversation_history)} messages")

    def _trim_transcription_buffer(self):
        """Trim transcription buffer to prevent memory bloat"""
        if len(self.transcription) > self.MAX_TRANSCRIPTION_BUFFER:
            self.transcription = self.transcription[-self.MAX_TRANSCRIPTION_BUFFER:]
            logger.info(f"Trimmed transcription buffer to {len(self.transcription)} entries")

    async def _safe_speech_state_check(self, operation_name: str):
        """Safely check speech state without deadlock risk"""
        try:
            # Use asyncio.wait_for with acquire/release pattern
            await asyncio.wait_for(self._speech_state_lock.acquire(), timeout=0.1)
            try:
                return self.is_speaking
            finally:
                self._speech_state_lock.release()
        except asyncio.TimeoutError:
            logger.warning(f"Speech state lock timeout in {operation_name}, assuming not speaking")
            return False

    async def _safe_speech_state_update(self, is_speaking: bool, operation_name: str):
        """Safely update speech state without deadlock risk"""
        try:
            # Use asyncio.wait_for with acquire/release pattern
            await asyncio.wait_for(self._speech_state_lock.acquire(), timeout=0.1)
            try:
                self.is_speaking = is_speaking
            finally:
                self._speech_state_lock.release()
        except asyncio.TimeoutError:
            logger.warning(f"Speech state lock timeout in {operation_name}, state update skipped")


    async def _send_filler_messages_for_context_retrieval(self):
        """Send filler messages specifically for context retrieval operations"""
        try:
            logger.info(f"Starting filler messages for context retrieval in language: {self.language}")
            
            # Quick initial delay to allow very fast cache hits to complete
            await asyncio.sleep(self.FILLER_INITIAL_DELAY)
            
            while not self._filler_done:
                if self._filler_paused:
                    await asyncio.sleep(0.5)
                    continue
                    
                # Use language-specific filler messages
                messages = FILLER_MESSAGES.get(self.language.lower(), FILLER_MESSAGES["english"])
                try:
                    import random as _rand
                    if messages:
                        # Randomize, avoid repeating the last one if possible
                        candidates = [m for m in messages if m != getattr(self, "_last_filler_message", "")]
                        if not candidates:
                            candidates = messages
                        message = _rand.choice(candidates)
                        self._last_filler_message = message
                    else:
                        message = ""
                except Exception:
                    message = messages[self._filler_message_index % len(messages)] if messages else ""
                    self._filler_message_index += 1
                
                logger.info(f"Sending filler message: '{message}' (direct to TTS)")
                # Use TTSSpeakFrame to bypass text processing pipeline and go directly to TTS
                await self.push_frame(TTSSpeakFrame(text=message))
                
                # Wait before sending next filler message
                await asyncio.sleep(self.FILLER_MESSAGE_INTERVAL)
                
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Error in filler messages: {str(e)}")

    async def _start_filler_messages(self):
        """Start filler messages for context retrieval"""
        # De-duplicate: don't start if already running
        if self._filler_task and not self._filler_task.done() and not self._filler_done:
            logger.debug("Filler already running; skipping restart")
            return
        logger.info("Starting filler messages for context retrieval")

        # Mark as running and set start timestamp first
        self._filler_done = False
        try:
            import time as _time
            self._filler_started_ts = _time.monotonic()
        except Exception:
            self._filler_started_ts = 0.0

        # Log filler start event
        if self.call_log_manager:
            self.call_log_manager.log_event("filler_started", "Starting filler messages for context retrieval", {
                "language": self.language,
                "filler_index": self._filler_message_index
            })

        # Send the first filler immediately so there is no perceived delay
        try:
            messages = FILLER_MESSAGES.get(self.language.lower(), FILLER_MESSAGES["english"])
            import random as _rand
            if messages:
                candidates = [m for m in messages if m != getattr(self, "_last_filler_message", "")]
                if not candidates:
                    candidates = messages
                message = _rand.choice(candidates)
                self._last_filler_message = message
            else:
                message = ""
            logger.info(f"Sending filler message: '{message}' (immediate, direct to TTS)")
            # Use TTSSpeakFrame to bypass text processing pipeline and go directly to TTS
            await self.push_frame(TTSSpeakFrame(text=message))
        except Exception as e:
            logger.warning(f"Failed to send immediate filler message: {e}")

        # Start the background loop after the immediate emission
        # If a previous task exists (rare), stop it now
        if self._filler_task and not self._filler_task.done():
            self._filler_task.cancel()
            try:
                await self._filler_task
            except Exception:
                pass
        self._filler_task = asyncio.create_task(self._send_filler_messages_for_context_retrieval())

    async def _stop_filler_messages(self):
        """Safely stop filler messages with proper cleanup"""
        logger.info("Stopping filler messages")
        
        # Log filler stop event
        if self.call_log_manager:
            try:
                import time as _time
                elapsed = 0.0
                if getattr(self, "_filler_started_ts", 0.0) and self._filler_started_ts > 0.0:
                    elapsed = _time.monotonic() - self._filler_started_ts
                
                self.call_log_manager.log_event("filler_stopped", "Stopping filler messages", {
                    "elapsed_seconds": elapsed,
                    "filler_index": self._filler_message_index
                })
            except Exception:
                pass
        
        # Enforce a minimum audible runtime so fillers aren't cut off immediately
        try:
            import time as _time
            if getattr(self, "_filler_started_ts", 0.0) and self._filler_started_ts > 0.0:
                elapsed = _time.monotonic() - self._filler_started_ts
                remaining = self.FILLER_MIN_RUNTIME - elapsed
                if remaining > 0:
                    await asyncio.sleep(remaining)
        except Exception:
            pass
        self._filler_done = True
        
        # Note: _filler_queue not used in this implementation - using simple task cancellation
        
        if self._filler_task and not self._filler_task.done():
            self._filler_task.cancel()
            try:
                await self._filler_task
            except asyncio.CancelledError:
                logger.debug("Filler task cancelled successfully")
            except Exception as e:
                logger.warning(f"Error during filler task cleanup: {str(e)}")
            finally:
                self._filler_task = None
        else:
            # Ensure state is consistent even if there was no task
            self._filler_task = None
        self._filler_started_ts = 0.0

    async def _start_delayed_fillers(self):
        """Start filler messages after 100ms delay - runs parallel with LLM processing"""
        try:
            # Wait 100ms to allow fast responses to complete (reduced from 300ms)
            logger.info("⏰ Sleeping 100ms before checking filler conditions...")
            await asyncio.sleep(0.1)

            # Debug the conditions
            logger.info(f"🔍 Filler conditions: _filler_done={self._filler_done}, is_user_speaking={self.is_user_speaking}")

            # Only start if not already done/running and user isn't speaking
            if not self._filler_done and not self.is_user_speaking:
                logger.info("🎵 Starting fillers after 100ms delay")
                await self._start_filler_messages()
            else:
                logger.info(f"❌ Filler conditions not met: done={self._filler_done}, speaking={self.is_user_speaking}")
                # If fillers were stopped before we could start, it means response was very fast
                if self._filler_done:
                    logger.info("ℹ️ Response was fast enough that fillers weren't needed")
        except asyncio.CancelledError:
            logger.info("🔄 Delayed filler task was cancelled")
            pass
        except Exception as e:
            logger.warning(f"Error in delayed filler start: {e}")

    async def _pause_filler_messages(self):
        """Temporarily pause filler messages"""
        if self._filler_task and not self._filler_task.done():
            self._filler_paused = True

    async def _resume_filler_messages(self):
        """Resume filler messages"""
        self._filler_paused = False

    async def _process_transcription_with_timeout(self):
        """Process transcription with a small delay to ensure we capture complete text"""
        try:
            # await asyncio.sleep(0.5)
            if self.current_transcription:
                await self._process_transcription()
        except asyncio.CancelledError:
            if self.current_transcription:
                await self._process_transcription()

    async def _stop_streaming(self):
        """Stop current streaming task with proper cleanup"""
        self._should_stop_streaming = True
        if self._streaming_task and not self._streaming_task.done():
            self._streaming_task.cancel()
            try:
                await self._streaming_task
            except asyncio.CancelledError:
                logger.debug("Streaming task cancelled successfully")
            except Exception as e:
                logger.warning(f"Error during streaming task cleanup: {str(e)}")
            finally:
                self._streaming_task = None

    async def _process_chat_with_streaming(self, payload):
        """Handle chat processing with streaming and tool calls"""
        try:
            # Reset streaming flag
            self._should_stop_streaming = False
            
            if not self.enabled_tools:
                enabled_tools = {}
            else:
                enabled_tools = self.enabled_tools
                
            # Convert messages to proper format
            user_messages = [msg for msg in payload.messages if msg["role"] == "user"]
            latest_query = user_messages[-1]["content"] if user_messages else ""

            # ALWAYS get context first (45ms) - New single LLM approach
            kb_context = await self._get_context_for_query(latest_query)
            formatted_context = self._format_context_for_llm(kb_context, latest_query)

            # Debug: Log what context we're providing to LLM
            logger.info(f"📚 Context provided to LLM: {len(kb_context)} chars")
            if kb_context:
                logger.debug(f"📚 Context preview: {kb_context[:200]}...")

            # Build dynamic tool instructions
            tool_instructions = self._build_tool_instructions(enabled_tools)
            enabled_tool_names = [tool_name for tool_name in enabled_tools.keys()]

            # Build system prompt - start with base system message from UI
            augmented_system_content = ""
            
            # Add RAG context if available
            if formatted_context and formatted_context.strip():
                augmented_system_content += f"{formatted_context}\n\n"
            
            # Check if booking tool is enabled - only then add time/date context
            booking_tool_enabled = "auto_service_booking_tool_storing_in_excel" in enabled_tools
            
            if booking_tool_enabled:
                # Get current timestamp for booking operations in Philippine timezone
                from datetime import datetime, timedelta
                import pytz
                
                # Set Philippine timezone (Asia/Manila - UTC+8)
                philippine_tz = pytz.timezone('Asia/Manila')
                now_ph = datetime.now(philippine_tz)
                
                current_timestamp = now_ph.strftime("%A, %B %d, %Y at %I:%M %p")
                current_date_formatted = now_ph.strftime("%d-%m-%Y")
                max_booking_date = (now_ph + timedelta(days=30)).strftime("%d-%m-%Y")
                
                # Add time context section
                augmented_system_content += (
                    f"═══════════════════════════════════════════════════════════════\n"
                    f"⏰ CURRENT TIME CONTEXT (Philippine Time - UTC+8)\n"
                    f"═══════════════════════════════════════════════════════════════\n\n"
                    f"Current Date & Time: {current_timestamp}\n"
                    f"Current Date (DD-MM-YYYY): {current_date_formatted}\n"
                    f"Booking Window: Up to {max_booking_date} (30 days from today)\n\n"
                    f"⚠️ IMPORTANT: Use this timestamp to:\n"
                    f"• Calculate if requested dates are within the 30-day booking window\n"
                    f"• Convert relative dates (tomorrow, next week) to DD-MM-YYYY format\n"
                    f"• Validate that booking dates haven't passed\n\n"
                )
            
            # Add the main system message from UI (contains all agent instructions)
            augmented_system_content += self.system_message
            

            system_msg = {"role": "system", "content": augmented_system_content}
            messages = [system_msg] + [{"role": msg["role"], "content": msg["content"]} for msg in payload.messages]

            # Build dynamic tools (excluding retrieve_relevant_context - context already provided)
            tools = self._build_dynamic_tools_without_rag(enabled_tools)

            # Debug: Log enabled tools configuration
            logger.info(f"🔧 Enabled tools config: {list(enabled_tools.keys()) if enabled_tools else 'EMPTY'}")

            # Validate tool structure
            tool_names = []
            for tool in tools:
                if 'function' in tool and 'name' in tool['function']:
                    tool_names.append(tool['function']['name'])
                else:
                    logger.error(f"Invalid tool structure detected: {tool}")

            logger.debug(f"Built {len(tools)} tools for LLM (no RAG): {tool_names}")

            # If no tools available, log warning
            if not tools:
                logger.warning("⚠️ No tools available for LLM - user queries requiring specific actions will fail")

            # Note: No RAG tool needed - context already provided via system message

            # Direct Groq streaming call with automatic retry and exponential backoff
            max_retries = 3  # Increased for capacity errors
            retry_count = 0
            response = None
            import time

            while retry_count <= max_retries:
                try:
                    logger.debug(f"Making Groq API call (attempt {retry_count + 1}/{max_retries + 1}) with {len(tools)} tools: {tool_names}")

                    # Add timeout to prevent hanging on slow API responses
                    response = self.groq_client.chat.completions.create(
                        messages=messages,
                        model=self.llm_engine.model,
                        stream=True,
                        tools=tools,
                        tool_choice="auto",  # Let AI decide when to use tools
                        timeout=10.0,  # 10 second timeout to fail fast
                        temperature=0.2,
                        top_p=0.1,
                    )
                    break  # Success, exit retry loop
                    
                except Exception as e:
                    error_str = str(e)
                    error_code = getattr(e, 'status_code', None)
                    logger.error(f"Groq API error (attempt {retry_count + 1}): {error_str}")
                    
                    # Handle 503 over capacity errors with exponential backoff
                    if error_code == 503 or "over capacity" in error_str or "503" in error_str:
                        if retry_count < max_retries:
                            retry_count += 1
                            backoff_time = (2 ** retry_count) * 0.5  # 1s, 2s, 4s
                            logger.warning(f"Groq over capacity. Retrying in {backoff_time}s (attempt {retry_count}/{max_retries})...")
                            await asyncio.sleep(backoff_time)
                            continue
                        else:
                            # Max retries reached, fail gracefully
                            logger.error("Groq over capacity after max retries. Failing gracefully.")
                            await self.push_frame(TextFrame(text="I'm experiencing high traffic right now. Please try again in a moment."))
                            return ""
                    
                    # Handle tool validation errors
                    elif "tool call validation failed" in error_str and retry_count < max_retries:
                        retry_count += 1
                        logger.warning(f"Tool validation error detected (attempt {retry_count}/{max_retries}). Rebuilding tools and retrying...")
                        
                        # Rebuild tools from scratch to ensure they're correct (no RAG)
                        tools = self._build_dynamic_tools_without_rag(enabled_tools)
                        
                        # Update tool_names for logging
                        tool_names = [t['function']['name'] for t in tools if 'function' in t and 'name' in t['function']]
                        logger.warning(f"Rebuilt tools list: {tool_names}")
                        
                        # Add explicit instruction about tool usage
                        if retry_count == 1:
                            messages.append({
                                "role": "system",
                                "content": f"CRITICAL: You can ONLY use these tools: {', '.join(tool_names)}. Use proper JSON format for all tool calls!"
                            })
                        await asyncio.sleep(0.5)  # Small delay before retry
                        continue
                    else:
                        # Other error or max retries reached, re-raise
                        raise
            
            if response is None:
                raise Exception("Failed to get response after retries")

            # Collect streaming response with sentence-boundary buffering for early TTS
            collected_content_parts = []
            collected_tool_calls = []

            # Optimized streaming with reduced buffering for smooth TTS
            import time as _time
            sentence_buffer_parts = []
            last_flush_ts = _time.monotonic()
            sent_to_tts = set()  # Track content already sent to TTS to prevent duplicates
            processed_content = set()  # Track content that has been processed to prevent reprocessing
            cumulative_sent_text = ""  # Track cumulative text sent to detect overlapping chunks
            
            # UI-optimized buffering: INCREASED for smoother playback (fix choppy audio)
            if self.is_ui_mode:
                MAX_WAIT_SEC = 0.15  # Increased buffering to reduce choppiness (was 0.06)
                MAX_CHARS = 90       # Larger chunks for smoother audio (was 45)
                MIN_WORDS = 6        # More complete phrases (was 3)
            else:
                # Twilio-optimized buffering: larger, more complete phrases
                MAX_WAIT_SEC = 0.10  # Allow more complete phrases
                MAX_CHARS = 60       # Larger chunks for Twilio
                MIN_WORDS = 4        # Higher word threshold for phone

            def _looks_like_code_fragment(text: str) -> bool:
                """Detect partial code/tool-call fragments that must never be spoken.
                This is intentionally conservative to avoid leaking tool/JSON/XML snippets to TTS.
                """
                if not text:
                    return False
                lower = text.lower()

                # Avoid flushing on obvious partial tags or JSON chunks
                # Unclosed angle bracket or brace suggests incomplete markup/JSON
                has_unclosed_angle = ('<' in text and '>' not in text)
                has_unclosed_brace = ('{' in text and '}' not in text)

                # Common tool/function markers (even partial) should block flush until resolved
                early_markers = [
                    '<function', 'function=', 'tool_call', 'collection_name', 'n_results', '"query"', "query:", 'arguments', 'tool', '</', '<?', '<!'
                ]
                has_marker = any(marker in lower for marker in early_markers)

                # A lone colon near the end often indicates a key: starting JSON-like content
                trailing_key_like = False
                if ':' in text and not any(p in lower for p in ['http://', 'https://']):
                    # Heuristic: ends with colon or colon followed by spaces/quote/open brace
                    stripped = text.rstrip()
                    if stripped.endswith(':') or stripped.endswith(': "') or stripped.endswith(': {'):
                        trailing_key_like = True

                return has_unclosed_angle or has_unclosed_brace or has_marker or trailing_key_like

            def _should_flush(text: str) -> bool:
                if not text:
                    return False

                # Never flush if the current buffer looks like a code/tool fragment
                if _looks_like_code_fragment(text):
                    return False
                    
                # ALWAYS flush on sentence-ending punctuation for natural boundaries
                if any(text.endswith(p) for p in (".", "?", "!", "\n")):
                    return True
                
                # For UI mode: be MORE selective about flushing to reduce choppiness and voice breaks
                if self.is_ui_mode:
                    # Only flush on commas if we have a substantial phrase (10+ words) - more conservative
                    if text.endswith(",") and len(text.split()) >= 10:
                        return True
                    # Only flush on word count if we have a complete thought (MIN_WORDS threshold)
                    if len(text.split()) >= MIN_WORDS and len(text) >= MAX_CHARS * 0.8:  # More conservative threshold
                        return True
                    # Prefer longer sentences in UI mode to reduce TTS frame frequency
                    if len(text.split()) >= 15:  # Longer sentences before flushing
                        return True
                else:
                    # Phone mode: more aggressive flushing for responsiveness
                    comma_threshold = 6
                    if text.endswith(",") and len(text.split()) >= comma_threshold:
                        return True
                    if len(text.split()) >= MIN_WORDS:
                        return True
                
                # Flush on long text with natural boundaries
                if len(text) >= MAX_CHARS:
                    # Look for the last comma or semicolon in the latter half
                    for char in (",", ";", ":"):
                        last_idx = text.rfind(char)
                        if last_idx > len(text) // 2:  # Found in latter half
                            return True
                    # If no natural boundary, flush at next word boundary
                    boundary_words = 9 if self.is_ui_mode else 10
                    if len(text.split()) >= boundary_words:
                        return True
                    
                # Time guard handled outside based on last_flush_ts
                return False

            def _sanitize_text_for_speech(text: str) -> str:
                """Remove code-like syntax and invalid characters from LLM output"""
                if not text:
                    return text
                
                import re
                
                # Check for code-like patterns
                forbidden_patterns = ["<function", "</", "=>", "function()", "<tag", "<?", "<!"]
                has_forbidden = any(pattern in text.lower() for pattern in forbidden_patterns)
                
                # Check for XML-like tags
                has_xml_tags = bool(re.search(r'<[^>]+>', text))
                
                # Check for JSON-like structures (tool parameter leak)
                # Patterns: {'key': 'value'} or {"key": "value"}
                has_json_dict = bool(re.search(r"['\"]?\w+['\"]?\s*:\s*['\"]?\w+", text))
                has_curly_braces = '{' in text and '}' in text
                
                #Remove asterisk and underscore (part of LLM formatted response)
                text = re.sub(r"\*", "", text)
                text = re.sub(r"\_", "", text)

                # Check for common tool parameter names
                tool_param_keywords = ['collection_name', 'n_results', 'query', 'zip_code', 'api_key']
                has_tool_params = any(keyword in text.lower() for keyword in tool_param_keywords)
                
                if has_forbidden or has_xml_tags or (has_curly_braces and has_json_dict) or has_tool_params:
                    logger.warning(f"Filtered code-like/tool-parameter response: {text[:100]}...")
                    # Flag that we need to retry - set a marker for retry logic
                    return "__INVALID_FUNCTION_SYNTAX__"
                
                return text
            
            def _add_ssml_breaks(text: str) -> str:
                """Add SSML break tags for natural pauses in speech - DISABLED for Cartesia"""
                # IMPORTANT: Cartesia TTS doesn't support SSML tags
                # Only enable SSML for providers that support it (ElevenLabs, Azure, Google)
                # For now, DISABLED to prevent breaks being spoken as text
                # TODO: Detect TTS provider and enable only for SSML-compatible providers
                return text
                
                # Original SSML code (disabled):
                # if not text or "__INVALID_FUNCTION_SYNTAX__" in text:
                #     return text
                # import random
                # for punct in ['. ', '? ', '! ']:
                #     if punct in text:
                #         break_time = random.choice(['100ms', '150ms', '200ms'])
                #         text = text.replace(punct, f'{punct[0]}<break time="{break_time}"/> ')
                # if ', ' in text:
                #     break_time = random.choice(['100ms', '150ms'])
                #     text = text.replace(', ', f',<break time="{break_time}"/> ')
                # return text
            
            async def _flush_sentence_if_any():
                nonlocal sentence_buffer_parts, last_flush_ts, collected_content_parts, sent_to_tts, processed_content, cumulative_sent_text
                if sentence_buffer_parts:
                    chunk_text = "".join(sentence_buffer_parts).strip()
                    # If the buffer looks like a code/tool fragment, delay flushing and wait for more tokens
                    if _looks_like_code_fragment(chunk_text):
                        # Reset the timer to wait a bit longer for the fragment to complete
                        last_flush_ts = _time.monotonic()
                        return
                    if chunk_text:
                        chunk_hash = hash(chunk_text.lower().strip())
                        if chunk_hash in processed_content:
                            logger.debug(f"Skipped already processed content: {chunk_text[:50]}...")
                            sentence_buffer_parts = []
                            last_flush_ts = _time.monotonic()
                            return
                        processed_content.add(chunk_hash)
                        sanitized_text = _sanitize_text_for_speech(chunk_text)
                        if sanitized_text and sanitized_text != "__INVALID_FUNCTION_SYNTAX__":
                            text_with_breaks = _add_ssml_breaks(sanitized_text)
                            text_to_send = text_with_breaks
                            if not text_with_breaks.endswith(('.', '?', '!', ',', ';', ':')):
                                text_to_send = text_with_breaks + " "

                            # Final safety check right before sending to TTS
                            if _looks_like_code_fragment(text_to_send) or _sanitize_text_for_speech(text_to_send) == "__INVALID_FUNCTION_SYNTAX__":
                                # Do not send; wait for more content
                                sentence_buffer_parts = []
                                last_flush_ts = _time.monotonic()
                                return

                            # Minimum filler audibility across Twilio & UI
                            MIN_FILLER_SEC = 0.4
                            meaningful_boundary = any(text_to_send.strip().endswith(p) for p in ('.', '?', '!')) or len(text_to_send.strip()) >= 20
                            try:
                                import time as _time2
                                elapsed = (_time2.monotonic() - self._filler_started_ts) if self._filler_started_ts else 999
                            except Exception:
                                elapsed = 999
                            if not self._filler_done and (meaningful_boundary or elapsed >= MIN_FILLER_SEC):
                                # Check if filler has played long enough to be useful
                                try:
                                    import time as _time2
                                    filler_elapsed = (_time2.monotonic() - self._filler_started_ts) if self._filler_started_ts else 999
                                    if filler_elapsed >= 0.8:  # At least 800ms for streaming content
                                        await self._stop_filler_messages()
                                    # else: let filler continue until minimum time met
                                except Exception:
                                    await self._stop_filler_messages()
                            # Improved deduplication: check for exact matches and overlapping content
                            text_normalized = text_to_send.strip().lower()
                            content_normalized = text_normalized.replace(" ", "").replace(".", "").replace(",", "").replace("!", "").replace("?", "").replace(";", "").replace(":", "")
                            content_hash = hash(content_normalized)
                            
                            # Check 1: Exact hash match
                            is_duplicate = content_hash in sent_to_tts
                            if is_duplicate:
                                self._skip_count += 1
                            
                            # Check 2: If not exact match, check if this text is a substring/suffix of already sent text
                            if not is_duplicate and len(content_normalized) > 10:
                                cumulative_normalized = cumulative_sent_text.replace(" ", "").replace(".", "").replace(",", "").replace("!", "").replace("?", "").replace(";", "").replace(":", "")
                                
                                # Check if normalized text is contained in cumulative sent text (full overlap)
                                if content_normalized in cumulative_normalized:
                                    is_duplicate = True
                                    self._skip_count += 1
                                    # Only log every 10th skip to reduce verbosity
                                    if self._skip_count % 10 == 0:
                                        logger.debug(f"Skipped {self._skip_count} overlapping/duplicate TTS chunks (last: {text_to_send[:50]}...)")
                                
                                # Check if cumulative text ends with a significant portion of this text (suffix overlap)
                                if not is_duplicate and cumulative_normalized:
                                    # Check if cumulative ends with a large portion of this content
                                    min_overlap_chars = min(15, len(content_normalized) // 2)
                                    if len(content_normalized) >= min_overlap_chars and len(cumulative_normalized) >= min_overlap_chars:
                                        cumulative_suffix = cumulative_normalized[-min_overlap_chars:]
                                        if cumulative_suffix in content_normalized[:min_overlap_chars * 2]:
                                            # Check overlap percentage
                                            overlap_start = content_normalized.find(cumulative_suffix)
                                            if overlap_start >= 0:
                                                overlap_length = len(cumulative_suffix)
                                                overlap_ratio = overlap_length / len(content_normalized)
                                                # If more than 40% of new content overlaps with recent sent content, skip it
                                                if overlap_ratio > 0.4:
                                                    is_duplicate = True
                                                    self._skip_count += 1
                                                    # Only log every 10th skip to reduce verbosity
                                                    if self._skip_count % 10 == 0:
                                                        logger.debug(f"Skipped {self._skip_count} overlapping/duplicate TTS chunks (last: {text_to_send[:50]}...)")
                                
                                # Check if this text starts with content we've already sent (prefix overlap)
                                if not is_duplicate and cumulative_normalized:
                                    # Check if new content starts with a significant portion of cumulative
                                    min_prefix_chars = min(15, len(content_normalized) // 2)
                                    if len(content_normalized) >= min_prefix_chars and len(cumulative_normalized) >= min_prefix_chars:
                                        content_prefix = content_normalized[:min_prefix_chars]
                                        if content_prefix in cumulative_normalized:
                                            # Check if this is mostly a repeat
                                            overlap_ratio = len(content_prefix) / len(content_normalized)
                                            if overlap_ratio > 0.4:
                                                is_duplicate = True
                                                self._skip_count += 1
                                                # Only log every 10th skip to reduce verbosity
                                                if self._skip_count % 10 == 0:
                                                    logger.debug(f"Skipped {self._skip_count} overlapping/duplicate TTS chunks (last: {text_to_send[:50]}...)")
                            
                            if not is_duplicate:
                                if not self._filler_done:
                                    # Allow fillers to play for minimum time before stopping
                                    try:
                                        import time as _time3
                                        filler_elapsed = (_time3.monotonic() - self._filler_started_ts) if self._filler_started_ts else 999
                                        if filler_elapsed >= 0.8:  # At least 800ms
                                            await self._stop_filler_messages()
                                    except Exception:
                                        await self._stop_filler_messages()
                                await self.push_frame(TextFrame(text=text_to_send))
                                sent_to_tts.add(content_hash)
                                # Update cumulative sent text (keep last 500 chars to avoid memory growth)
                                cumulative_sent_text += " " + text_normalized
                                if len(cumulative_sent_text) > 500:
                                    cumulative_sent_text = cumulative_sent_text[-500:]
                                logger.debug(f"Sent to TTS: {text_to_send[:50]}...")
                                collected_content_parts.append(text_to_send)
                                # Reset skip count when we successfully send content
                                if self._skip_count > 0:
                                    logger.debug(f"Skipped {self._skip_count} duplicate/overlapping chunks before sending this content")
                                    self._skip_count = 0
                            else:
                                # Only log every 10th skip or when skip count is significant
                                if self._skip_count % 10 == 0 or self._skip_count == 1:
                                    logger.debug(f"Skipped duplicate TTS: {text_to_send[:50]}... (total skips: {self._skip_count})")
                        elif sanitized_text == "__INVALID_FUNCTION_SYNTAX__":
                            # Do NOT append or speak this marker, just log and skip
                            logger.warning("Detected invalid function syntax in LLM output. Skipping this chunk and triggering retry if needed.")
                            # Optionally, set a flag here if you want to trigger a retry
                            # e.g. self._invalid_function_syntax_detected = True
                            pass
                    sentence_buffer_parts = []
                    last_flush_ts = _time.monotonic()

            # Wrap streaming loop to catch tool validation errors that occur during streaming
            streaming_retry_count = 0
            max_streaming_retries = 2
            streaming_success = False
            
            while streaming_retry_count <= max_streaming_retries and not streaming_success:
                try:
                    for chunk in response:
                        # Check for interruption
                        if self._should_stop_streaming:
                            break

                        delta = chunk.choices[0].delta

                        # Handle content streaming (buffered by sentence)
                        if delta.content:
                            # Don't add to collected_content_parts here - it will be added in _flush_sentence_if_any
                            sentence_buffer_parts.append(delta.content)

                            buffered_text = "".join(sentence_buffer_parts)
                            # Time guard
                            waited = _time.monotonic() - last_flush_ts
                            if _should_flush(buffered_text) or waited >= MAX_WAIT_SEC or len(buffered_text) >= MAX_CHARS:
                                if not self._should_stop_streaming:
                                    await _flush_sentence_if_any()
                        
                        # Handle tool calls streaming
                        if delta.tool_calls:
                            # Initialize tool calls list if needed
                            while len(collected_tool_calls) < len(delta.tool_calls):
                                collected_tool_calls.append({
                                    "id": "",
                                    "function": {"name": "", "arguments": ""},
                                    "type": "function"
                                })
                            
                            for i, tool_call_delta in enumerate(delta.tool_calls):
                                if tool_call_delta.id:
                                    collected_tool_calls[i]["id"] = tool_call_delta.id
                                
                                if tool_call_delta.function:
                                    if tool_call_delta.function.name:
                                        collected_tool_calls[i]["function"]["name"] = tool_call_delta.function.name
                                    if tool_call_delta.function.arguments:
                                        collected_tool_calls[i]["function"]["arguments"] += tool_call_delta.function.arguments
                    
                    # If we got here without exception, streaming was successful
                    streaming_success = True
                    
                except Exception as e:
                    error_str = str(e)
                    logger.error(f"Error during streaming (attempt {streaming_retry_count + 1}): {error_str}")
                    
                    # Ensure filler messages are stopped on error
                    try:
                        await self._stop_filler_messages()
                    except Exception as filler_error:
                        logger.warning(f"Error stopping filler messages: {filler_error}")
                    
                    # Handle tool validation errors during streaming
                    if "tool call validation failed" in error_str and streaming_retry_count < max_streaming_retries:
                        streaming_retry_count += 1
                        logger.warning(f"Tool validation error during streaming. Retrying entire request (attempt {streaming_retry_count}/{max_streaming_retries})...")
                        
                        # Clear collected data for fresh retry
                        collected_content_parts = []
                        collected_tool_calls = []
                        sentence_buffer_parts = []
                        sent_to_tts = set()
                        processed_content = set()
                        
                        # Rebuild tools (no RAG)
                        tools = self._build_dynamic_tools_without_rag(enabled_tools)
                        
                        # Add stricter system message about tool format
                        messages.append({
                            "role": "system",
                            "content": "CRITICAL: When calling tools, use ONLY the function name, NOT 'function_name=arguments'. Use proper JSON tool calling format."
                        })
                        
                        # Retry the entire API call with new tools
                        try:
                            response = self.groq_client.chat.completions.create(
                                messages=messages,
                                model=self.llm_engine.model,
                                stream=True,
                                tools=tools,
                                tool_choice="auto",
                                timeout=10.0,
                                temperature=0.2,
                                top_p=0.1,
                            )
                            await asyncio.sleep(0.5)
                            continue  # Retry streaming loop
                        except Exception as retry_error:
                            logger.error(f"Retry failed: {retry_error}")
                            raise
                    else:
                        # Not a tool validation error or max retries reached
                        # Send fallback response to prevent call hanging
                        logger.error(f"Streaming failed after {max_streaming_retries} retries. Sending fallback response.")
                        await self.push_frame(TextFrame(text="I'm experiencing some technical difficulties. Please try again."))
                        return "I'm experiencing some technical difficulties. Please try again."

            # Flush any remaining buffered sentence
            if not self._should_stop_streaming:
                await _flush_sentence_if_any()
                
                # TTS spacing is now handled by the queue processor

            # Stop fillers when we have response content ready (but allow minimum play time)
            if self._filler_task and not self._filler_done:
                try:
                    import time as _time
                    elapsed = (_time.monotonic() - self._filler_started_ts) if self._filler_started_ts else 999
                    min_filler_time = 1.0  # Minimum 1 second for filler to be heard

                    if elapsed >= min_filler_time:
                        logger.info(f"Response content ready - stopping filler messages (played {elapsed:.1f}s)")
                        await self._stop_filler_messages()
                    else:
                        logger.info(f"Response ready but filler needs {min_filler_time - elapsed:.1f}s more to be heard")
                        # Let fillers continue for minimum time
                except Exception:
                    logger.info("Response content ready - stopping filler messages")
                    await self._stop_filler_messages()
            
            # Process tool calls if any were collected and not interrupted
            if collected_tool_calls and collected_tool_calls[0]["function"]["name"] and not self._should_stop_streaming:
                tool_call = collected_tool_calls[0]
                function_name = tool_call["function"]["name"]
                
                # Log tool call event
                if self.call_log_manager:
                    self.call_log_manager.log_event("tool_call", f"Tool called: {function_name}", {
                        "function_name": function_name,
                        "arguments": tool_call["function"]["arguments"],
                        "tool_id": tool_call.get("id", "")
                    }, critical=True)

                try:
                    # Sanitize JSON arguments before parsing
                    raw_json_str = tool_call["function"]["arguments"]

                    # Handle concatenated JSON objects (CRITICAL FIX)
                    import re

                    # Check if we have concatenated JSON objects like {"a":1}{"b":2}
                    if raw_json_str.count('{') > 1 and raw_json_str.count('}') > 1:
                        logger.warning(f"Detected concatenated JSON objects: {raw_json_str[:100]}...")

                        # Find all complete JSON objects
                        json_objects = []
                        brace_count = 0
                        start_idx = -1

                        for i, char in enumerate(raw_json_str):
                            if char == '{':
                                if brace_count == 0:
                                    start_idx = i
                                brace_count += 1
                            elif char == '}':
                                brace_count -= 1
                                if brace_count == 0 and start_idx != -1:
                                    # Found complete JSON object
                                    json_obj = raw_json_str[start_idx:i+1]
                                    json_objects.append(json_obj)
                                    start_idx = -1

                        if json_objects:
                            # Use the first complete JSON object (most likely the intended one)
                            raw_json_str = json_objects[0]
                            logger.info(f"Extracted first JSON object from concatenated input: {raw_json_str[:100]}...")
                        else:
                            # Fallback: try to extract single object
                            first_brace = raw_json_str.find('{')
                            last_brace = raw_json_str.rfind('}')
                            if first_brace != -1 and last_brace != -1:
                                raw_json_str = raw_json_str[first_brace:last_brace + 1]

                    # Remove any extra text after the last closing brace
                    last_brace = raw_json_str.rfind('}')
                    if last_brace != -1:
                        raw_json_str = raw_json_str[:last_brace + 1]

                    # Remove any text before the first opening brace
                    first_brace = raw_json_str.find('{')
                    if first_brace != -1:
                        raw_json_str = raw_json_str[first_brace:]

                    # Remove comments (// or /* */)
                    raw_json_str = re.sub(r'//.*?$', '', raw_json_str, flags=re.MULTILINE)
                    raw_json_str = re.sub(r'/\*.*?\*/', '', raw_json_str, flags=re.DOTALL)

                    # Log cleaned JSON for debugging
                    logger.debug(f"Cleaned tool arguments JSON: {raw_json_str[:200]}...")

                    raw_args = json.loads(raw_json_str)

                    # Add guardrails: Fix common type mismatches
                    if function_name == "product_api_locator":
                        # Accept location_or_zip as the main parameter
                        if "location_or_zip" in raw_args and raw_args["location_or_zip"]:
                            # Optionally, normalize or clean the value here if needed
                            pass
                        else:
                            logger.error("Missing location_or_zip parameter for product_api_locator")
                            await self.push_frame(TextFrame(
                                text=" "
                            ))
                            return ""

                    # Import and use validation from chat_service
                    from App.routes.agent.chat_service import validate_tool_arguments
                    # args = validate_tool_arguments(function_name, raw_args)
                    args = raw_args
                    logger.info(f"Validated arguments for {function_name}: {args}")
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse tool arguments: {str(e)}")
                    logger.error(f"Raw tool arguments that failed: {tool_call['function']['arguments'][:500]}")
                    logger.error(f"Cleaned JSON that failed: {raw_json_str[:500] if 'raw_json_str' in locals() else 'N/A'}")
                    await self.push_frame(TextFrame(text="I had trouble understanding the request parameters. Please try again."))
                    return ""
                except ValueError as e:
                    logger.error(f"Tool argument validation failed: {str(e)}")
                    await self.push_frame(TextFrame(text="The request contains invalid parameters. Please check your input and try again."))
                    return ""

                
                if function_name in ["book_service_appointment","reschedule_booking","book_test_drive"]:
                    tool_config=enabled_tools.get("auto_service_booking_tool_storing_in_excel",{})
                else:
                    tool_config = enabled_tools.get(function_name, {})
                # Execute tool call
                tool_result = await self._execute_tool_call(function_name, args, tool_config, enabled_tool_names)
                
                # Log tool response event
                if self.call_log_manager:
                    self.call_log_manager.log_event("tool_response", f"Tool response: {function_name}", {
                        "function_name": function_name,
                        "result_length": len(str(tool_result)) if tool_result else 0,
                        "success": tool_result is not None
                    })

                if not self._should_stop_streaming:
                    # Continue with the rest of the conversation flow
                    messages.append({
                        "role": "assistant",
                        "tool_calls": [{
                            "id": tool_call["id"],
                            "function": {
                                "name": function_name,
                                "arguments": tool_call["function"]["arguments"],
                            },
                            "type": "function",
                        }],
                    })

                    # Format tool result for better LLM understanding
                    if function_name == "retrieve_relevant_context":
                        if tool_result and tool_result.strip():
                            formatted_result = f"Here is the relevant information from our knowledge base:\n\n{tool_result}\n\nPlease use this information to provide a helpful answer to the user's question."
                        else:
                            formatted_result = "No relevant information found in the knowledge base for this query."
                    else:
                        formatted_result = str(tool_result)

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "content": formatted_result,
                    })

                    # Get final response after tool execution
                    final_response = self.groq_client.chat.completions.create(
                        messages=messages,
                        model=self.llm_engine.model,
                        stream=True,
                        tools=tools,
                        tool_choice="none",  # Don't allow tool calls in final response
                        temperature=0.2,
                        top_p=0.1,
                    )

                    # Stream the final response (after tool execution)
                    sentence_buffer_parts_final = []

                    async def _flush_final_sentence():
                        nonlocal sentence_buffer_parts_final, sent_to_tts
                        if sentence_buffer_parts_final:
                            chunk_text = "".join(sentence_buffer_parts_final).strip()
                            if chunk_text:
                                # Use same duplicate detection as main streaming
                                content_normalized = chunk_text.strip().lower().replace(" ", "").replace(".", "").replace(",", "").replace("!", "").replace("?", "").replace(";", "").replace(":", "")
                                content_hash = hash(content_normalized)
                                chunk_text = re.sub(r"\*", "", chunk_text)
                                chunk_text = re.sub(r"\_", "", chunk_text)

                                if content_hash not in sent_to_tts:
                                    # Stop filler messages immediately before sending final response
                                    if not self._filler_done:
                                        await self._stop_filler_messages()

                                    await self.push_frame(TextFrame(text=chunk_text + " "))
                                    sent_to_tts.add(content_hash)
                                    logger.debug(f"Sent final response to TTS: {chunk_text[:50]}...")
                                else:
                                    logger.debug(f"Skipped duplicate final response: {chunk_text[:50]}...")
                            sentence_buffer_parts_final = []

                    for chunk in final_response:
                        if self._should_stop_streaming:
                            break

                        if chunk.choices[0].delta.content:
                            content = chunk.choices[0].delta.content
                            collected_content_parts.append(content)
                            sentence_buffer_parts_final.append(content)

                            # Flush on sentence boundaries
                            if any(content.endswith(p) for p in ['. ', '? ', '! ', '.\n', '?\n', '!\n']):
                                await _flush_final_sentence()

                    # Flush any remaining content
                    await _flush_final_sentence()

            # Return collected content (for conversation history)
            final_response_text = "".join(collected_content_parts) if not self._should_stop_streaming else ""
            return final_response_text
            
            # If we detected invalid function syntax, retry with corrective prompt
            if "__INVALID_FUNCTION_SYNTAX__" in final_response_text:
                logger.warning("Detected invalid function syntax/tool parameter leak in LLM response - retrying with corrective prompt")
                
                # Add corrective message
                messages.append({
                    "role": "system",
                    "content": "CRITICAL ERROR: You output tool call parameters or code syntax in your spoken response! NEVER speak JSON, dictionaries, function names, or technical parameters. These are INTERNAL ONLY. The user should only hear natural, conversational language. Please provide a proper natural language response to the user's question without any technical syntax."
                })
                
                # Retry once
                try:
                    retry_response = self.groq_client.chat.completions.create(
                        messages=messages,
                        model=self.llm_engine.model,
                        stream=True,
                        tools=tools,
                        tool_choice="auto",
                        temperature=0.2,
                        top_p=0.1,
                    )
                    
                    # Stream the retry response
                    retry_parts = []
                    for chunk in retry_response:
                        if self._should_stop_streaming:
                            break
                        if chunk.choices[0].delta.content:
                            retry_parts.append(chunk.choices[0].delta.content)
                            await self.push_frame(TextFrame(text=chunk.choices[0].delta.content))
                    
                    final_response_text = "".join(retry_parts)
                    logger.info("Successfully retried after invalid function syntax")
                    
                except Exception as retry_error:
                    logger.error(f"Retry after invalid syntax failed: {retry_error}")
                    final_response_text = "Let me try that again. Could you please repeat your question?"
                    await self.push_frame(TextFrame(text=final_response_text))
            
            # Return collected content (for conversation history)
            return final_response_text
            
        except asyncio.CancelledError:
            logger.debug("Streaming chat was cancelled")
            return ""
        except aiohttp.ClientError as e:
            logger.error(f"Network error in streaming chat: {str(e)}")
            if not self._should_stop_streaming:
                await self.push_frame(TextFrame(text="I'm experiencing network issues. Please check your connection and try again."))
            return ""
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing error in streaming chat: {str(e)}")
            if not self._should_stop_streaming:
                await self.push_frame(TextFrame(text="I received an invalid response. Please try rephrasing your request."))
            return ""
        except KeyError as e:
            logger.error(f"Missing expected data in streaming chat: {str(e)}")
            if not self._should_stop_streaming:
                await self.push_frame(TextFrame(text="I'm missing some required information. Please try again."))
            return ""
        except Exception as e:
            logger.error(f"Unexpected error in streaming chat: {str(e)}", exc_info=True)
            if not self._should_stop_streaming:
                await self.push_frame(TextFrame(text="I apologize, but I'm experiencing technical difficulties. Please try again."))
            return ""

    @resilient_handler("I'm having trouble with that request. Please try again.")
    async def _execute_tool_call(self, function_name, args, tool_config, enabled_tool_names):
        """Execute individual tool calls"""
        
        
        if "auto_service_booking_tool_storing_in_excel" in enabled_tool_names:
            enabled_tool_names.append("book_test_drive")
            enabled_tool_names.append("book_service_appointment")
            enabled_tool_names.append("reschedule_booking")

            
        if function_name == "send_email":
            if function_name in enabled_tool_names:
                tool_result = send_email(
                    sender_email=tool_config.get("sender_email", ""),
                    sender_password=tool_config.get("sender_password", ""),
                    **args
                )
                
                if "successfully" not in str(tool_result).lower():
                    await self.push_frame(TextFrame(text="There was an issue sending the email. Please try again."))
            else:
                tool_result = "Email functionality is not available at the moment."
                await self.push_frame(TextFrame(text="I'm sorry, but email functionality is not enabled for this call."))

        elif function_name == "transfer_to_agent_voice":
            if function_name in enabled_tool_names:
                await self.push_frame(TextFrame(text="I'm connecting you to a live agent. Please hold on."))
                await asyncio.sleep(self.AGENT_TRANSFER_DELAY)
                
                try:
                    tool_result = transfer_to_agent_voice(
                        call_sid=self.call_id,
                        twilio_account_sid=tool_config.get("twilio_account_sid", ""),
                        twilio_auth_token=tool_config.get("twilio_auth_token", ""),
                        workflow_sid=tool_config.get("twilio_workflow_sid", ""),
                        workspace_sid=tool_config.get("twilio_workspace_sid", ""),
                    )
                except Exception as e:
                    tool_result = f"Agent transfer failed"
                    await self.push_frame(TextFrame(text="I couldn't connect you to an agent right now. How else can I help you?"))
            else:
                tool_result = "Agent transfer is not available at the moment."
                await self.push_frame(TextFrame(text="I'm sorry, but agent transfer is not enabled for this call."))
        #------
        elif function_name == "transfer_to_number":
            if function_name in enabled_tool_names:
                await self.push_frame(TextFrame(text="I'm connecting you to a human agent. Please hold on."))
                await asyncio.sleep(self.AGENT_TRANSFER_DELAY)
                
                try:
                    tool_result = transfer_to_number(
                        call_sid=self.call_id,
                        twilio_account_sid=tool_config.get("twilio_account_sid", ""),
                        twilio_auth_token=tool_config.get("twilio_auth_token", ""),
                        target_number=tool_config.get("human_number", "")
                    )
                except Exception as e:
                    tool_result = f"Agent transfer failed"
                    await self.push_frame(TextFrame(text="I couldn't connect you to a human agent right now. How else can I help you?"))
            else:
                tool_result = "Agent transfer is not available at the moment."
                await self.push_frame(TextFrame(text="I'm sorry, but agent transfer is not enabled for this call."))

        elif function_name == "hangup_call":
            if function_name in enabled_tool_names:
                await self.push_frame(TextFrame(text="Thank you for calling. Have a great day! Goodbye."))
                await asyncio.sleep(self.HANGUP_DELAY)

                tool_result = hangup_voice_call(
                    call_sid=self.call_id,
                    twilio_account_sid=tool_config.get("twilio_account_sid", ""),
                    twilio_auth_token=tool_config.get("twilio_auth_token", "")
                )
            else:
                tool_result = "Call termination is not available through this method."

                await self.push_frame(TextFrame(text="I cannot end the call for you. You can hang up whenever you're ready."))

        elif function_name == "collect_travel_booking_info":
            if function_name in enabled_tool_names:
                try:
                    tool_result = collect_travel_booking_info(**args)
                    # The tool function returns the response text to speak to the user
                    await self.push_frame(TextFrame(text=tool_result))
                except Exception as e:
                    logger.error(f"Error in collect_travel_booking_info: {e}")
                    tool_result = "I apologize, but there was an issue collecting your booking information. Could you please repeat that?"
                    await self.push_frame(TextFrame(text=tool_result))
            else:
                tool_result = "Travel booking functionality is not available at the moment."
                await self.push_frame(TextFrame(text="I'm sorry, but travel booking is not enabled for this call."))

        elif function_name == "product_api_locator":
            if function_name in enabled_tool_names:
                from App.routes.tools.tools import product_api_locator
                location_or_zip = args.get("location_or_zip") or args.get("zip_code")  # Support both old and new parameter names

                # Add debug logging
                logger.info(f"[DEBUG] product_api_locator called with location_or_zip: {location_or_zip!r}")

                try:
                    tool_result = product_api_locator(
                        location_or_zip=location_or_zip,
                        cust_id=tool_config.get("cust_id", ""),
                        secret_code=tool_config.get("secret_code", ""),
                        api_url=tool_config.get("api_url", "")
                    )
                except Exception as e:
                    tool_result = f"Error locating stores: {str(e)}"
                    await self.push_frame(TextFrame(text="I'm having trouble finding store locations right now. Please visit our website for store locations."))
            else:
                tool_result = "Store locator is not available at the moment."
                await self.push_frame(TextFrame(text="I'm sorry, but store locator functionality is not enabled for this call."))

        elif function_name == "book_test_drive":
            if function_name in enabled_tool_names:
                # print("*******************************llm1",tool_config)

                tool_config= AutoServiceBookingToolStoringInExcel(**tool_config)
                try:            
                    # Call the book_test_drive function
                    tool_result = await book_test_drive(
                        vehicle_model=args.get("vehicle_model", ""),
                        name=args.get("name", ""),
                        mobile_number=args.get("mobile_number", ""),
                        preferred_date=args.get("preferred_date", ""),
                        preferred_time=args.get("preferred_time", ""),
                        sales_consultant_name=args.get("sales_consultant_name", "Unassigned"),
                        call_sid=self.call_id,
                        tool_config=tool_config
                    )
                    
                except Exception as e:
                    logger.error(f"Error in book_test_drive: {e}")
                    tool_result = f"Error booking test drive, please try again later."
            else:
                tool_result = "Test drive booking is not available at the moment."
                await self.push_frame(TextFrame(text="I'm sorry, but test drive booking is not enabled for this call."))

        elif function_name == "book_service_appointment":
            if function_name in enabled_tool_names:
                # print("*******************************llm2",tool_config)

                tool_config= AutoServiceBookingToolStoringInExcel(**tool_config)
                try:
                    slot_number_raw = args.get("slot_number", 1)
                    if isinstance(slot_number_raw, str):
                        try:
                            slot_number = int(slot_number_raw)
                            logger.info(f"Converted slot_number from string '{slot_number_raw}' to integer {slot_number}")
                        except ValueError:
                            logger.error(f"Invalid slot_number: {slot_number_raw}, using default 1")
                            slot_number = 1
                    else:
                        slot_number = slot_number_raw
                    
                    # Validate slot_number range
                    if slot_number not in [1, 2, 3, 4]:
                        logger.warning(f"slot_number {slot_number} out of range, defaulting to 1")
                        slot_number = 1
                    
                    # Validate and normalize service_type
                    service_type_raw = args.get("service_type", "General Repair")
                    service_type_mapping = {
                        "general repair": "General Repair",
                        "generalrepair": "General Repair",
                        "repair": "General Repair",
                        "pms": "PMS",
                        "preventive maintenance": "PMS",
                        "maintenance": "PMS",
                        "warranty": "Warranty"
                    }
                    service_type_normalized = service_type_mapping.get(service_type_raw.lower(), service_type_raw)
                    
                    # Final validation: must be one of the three exact values
                    if service_type_normalized not in ["General Repair", "PMS", "Warranty"]:
                        logger.warning(f"Invalid service_type '{service_type_raw}', defaulting to 'General Repair'")
                        service_type_normalized = "General Repair"
                    
                    logger.info(f"Service appointment params: slot={slot_number} (type: {type(slot_number)}), service_type={service_type_normalized}")
                    
                    # Call the book_service_appointment function
                    tool_result = await book_service_appointment(
                        name=args.get("name", ""),
                        mobile_number=args.get("mobile_number", ""),
                        vehicle_model=args.get("vehicle_model", ""),
                        plate_number=args.get("plate_number", ""),
                        preferred_date=args.get("preferred_date", ""),
                        slot_number=slot_number,
                        service_type=service_type_normalized,
                        call_sid=self.call_id,
                        odometer=args.get("odometer", "—"),
                        remarks=args.get("remarks", "—"),
                        tool_config=tool_config
                    )
                    
                except Exception as e:
                    logger.error(f"Error in book_service_appointment: {e}")
                    tool_result = f"Error booking service appointment, please try again later."
            else:
                tool_result = "Service appointment booking is not available at the moment."
                await self.push_frame(TextFrame(text="I'm sorry, but service appointment booking is not enabled for this call."))

        elif function_name == "reschedule_booking":
            if function_name in enabled_tool_names:
                # print("*******************************llm3",tool_config)

                tool_config= AutoServiceBookingToolStoringInExcel(**tool_config)
                try:
                    
                    # Call the reschedule_booking function
                    tool_result = await reschedule_booking(
                        booking_reference=args.get("booking_reference", ""),
                        new_preferred_date=args.get("new_preferred_date", ""),
                        new_preferred_time=args.get("new_preferred_time", ""),
                        call_sid=self.call_id,
                        tool_config=tool_config
                    )
                    
                    # Provide user feedback based on result and extract booking details
                    if "Successfully rescheduled" in tool_result:
                        # Extract details from tool_result
                        # Format: "Successfully rescheduled Test Drive for John Smith. Original booking: 24-11-2025 at 10:00 AM. New booking: 25-11-2025 at 2:00 PM. Booking Reference: TD0001"
                        
                        # Parse the response to extract key information
                        booking_type = ""
                        original_date = ""
                        original_time = ""
                        new_date = ""
                        new_time = ""
                        booking_ref = ""
                        
                        try:
                            if "Test Drive" in tool_result:
                                booking_type = "test drive"
                            elif "Service Appointment" in tool_result:
                                booking_type = "service appointment"
                            
                            if "Original booking:" in tool_result:
                                original_part = tool_result.split("Original booking:")[1].split(".")[0].strip()
                                if " at " in original_part:
                                    parts = original_part.split(" at ")
                                    original_date = parts[0].strip()
                                    original_time = parts[1].strip()
                            
                            if "New booking:" in tool_result:
                                new_part = tool_result.split("New booking:")[1].split(".")[0].strip()
                                if " at " in new_part:
                                    parts = new_part.split(" at ")
                                    new_date = parts[0].strip()
                                    new_time = parts[1].strip()
                            
                            if "Booking Reference:" in tool_result:
                                booking_ref = tool_result.split("Booking Reference:")[-1].strip()
                        except Exception as e:
                            logger.warning(f"Error parsing reschedule response: {e}")
                        
                        # Construct response
                        if booking_type and original_date and new_date and booking_ref:
                            await self.push_frame(TextFrame(
                                text=f"Perfect! I've rescheduled your {booking_type}. Your original booking was {original_date} at {original_time}. Your new booking is {new_date} at {new_time}. Your booking reference remains {booking_ref}. Is there anything else I can help you with?"
                            ))
                        else:
                            await self.push_frame(TextFrame(
                                text="Great! Your appointment has been rescheduled successfully. Is there anything else I can help you with?"
                            ))
                    elif "not found" in tool_result.lower():
                        await self.push_frame(TextFrame(
                            text="I couldn't find a booking with that reference number. Could you please verify the booking reference and try again?"
                        ))
                    else:
                        logger.warning(f"Reschedule booking returned: {tool_result}")
                        await self.push_frame(TextFrame(
                            text="I've noted your reschedule request. Our team will confirm the changes with you shortly."
                        ))
                        
                except Exception as e:
                    logger.error(f"Error in reschedule_booking: {e}")
                    tool_result = f"Error rescheduling booking, please try again later."
            else:
                tool_result = "Rescheduling is not available at the moment."
                await self.push_frame(TextFrame(text="I'm sorry, but rescheduling is not enabled for this call."))

        elif function_name == "generate_salesforce_case_ticket":
            if function_name in enabled_tool_names:
                try:
                    tool_result = generate_salesforce_case_ticket(
                        subject=args.get("subject", ""),
                        email=args.get("email", ""),
                        description=args.get("description", ""),
                        name=args.get("name", ""),
                        client_id=tool_config.get("client_id", ""),
                        client_secret=tool_config.get("client_secret", ""),
                        refresh_token=tool_config.get("refresh_token", ""),
                        priority=args.get("priority", "Medium"),
                        supplied_phone=args.get("supplied_phone")
                    )
                    if "successfully" not in str(tool_result).lower() and "failed" not in str(tool_result).lower():
                        await self.push_frame(TextFrame(text="There was an issue creating the support ticket. Please try again."))
                except Exception as e:
                    logger.error(f"Error creating Salesforce case: {e}")
                    await self.push_frame(TextFrame(text="I'm having trouble creating the support ticket right now. Please try again."))
                    tool_result = f"Failed to create Salesforce case"
            else:
                await self.push_frame(TextFrame(text="I'm sorry, but Salesforce case creation is not enabled for this call."))
                tool_result = "Salesforce case creation not enabled"

        else:
            tool_result = f"Unknown tool: {function_name}"

        return tool_result

    def _build_tool_instructions(self, enabled_tools):
        """Build tool usage instructions based on enabled tools"""
        if not enabled_tools:
            return ""

        # Define tool instruction templates
        tool_instruction_map = {
            "transfer_to_agent_voice": "Use the tool `transfer_to_agent_voice` if the user asks to talk to a human agent. and user says i want to talk to an agent, transfer to agent, connect me to a human, etc. ",
            "hangup_call": "Use the tool `hangup_call` if the user asks to end the call. and user says hang up, end call, disconnect, etc. ",
            "send_email": "Use the tool `send_email` if the user asks to send an email. Before sending an email, ensure user has provided the correct email address and verify the email bye announcing email character by character. ",
            "retrieve_relevant_context": "ALWAYS use the tool `retrieve_relevant_context` first for any question that could be answered from your knowledge base before providing a response. ",
            "product_api_locator": "Use the tool `product_api_locator` when the user asks for store locations, nearby stores, where to buy products, or store finder. Ask for their zip code if not provided. ",
            "transfer_to_number": "Use the tool `transfer_to_number` when the user says phrases like 'I want to talk to a human', 'connect me to an agent', 'transfer me to support', or 'I want to speak with a person'. This tool immediately transfers the active call to a live human agent using Twilio's voice call transfer. Use this only after confirming that the user truly wants to talk to a human.",
            "generate_salesforce_case_ticket": "Use the tool `generate_salesforce_case_ticket` if the user wants to create a support ticket, case, or report an issue. Collect all necessary information including subject, description, customer name, email, and optionally phone number before creating the ticket. ",
            "auto_service_booking_tool_storing_in_excel": "book_test_drive: 🚨 CRITICAL: Use `book_test_drive` ONLY for TEST DRIVE bookings. You MUST collect ALL 6 items before calling this tool: 1) Vehicle Model, 2) Full Name, 3) Mobile Number (digits only), 4) Preferred Date (DD-MM-YYYY), 5) Preferred Time (HH:MM AM/PM - NOT 'morning' or 'afternoon'), 6) Sales Consultant Name (or 'Unassigned'). NEVER call this tool until you have specific values for ALL 6 fields. Ask questions ONE AT A TIME and wait for answers. | book_service_appointment: 🚨 ULTRA CRITICAL: Use `book_service_appointment` ONLY for SERVICE APPOINTMENTS. You MUST ask ALL questions and collect ALL data BEFORE calling this tool. REQUIRED COLLECTION ORDER: 1) Full Name, 2) Mobile Number (digits), 3) Vehicle Model, 4) Plate Number, 5) Preferred Date (DD-MM-YYYY), 6) Slot Number (ASK: 'Say 1, 2, 3, or 4' - use INTEGER not string), 7) Service Type (ASK: 'General Repair, PMS, or Warranty?' - use EXACT enum value), 8) If PMS: Odometer reading (REQUIRED), 9) Remarks (optional). VALIDATION: slot_number must be integer 1–4, service_type must be EXACTLY 'General Repair', 'PMS', or 'Warranty'. DO NOT CALL TOOL UNTIL ALL FIELDS ARE COLLECTED! | reschedule_booking: 🚨 CRITICAL: Use `reschedule_booking` when customer wants to CHANGE their existing booking date/time. REQUIRED: 1) Booking Reference Number (e.g., 'TD0001', 'SA0001') - customer MUST provide this, 2) New Preferred Date (DD-MM-YYYY), 3) New Preferred Time (HH:MM AM/PM). FLOW: Ask for reference → Tool retrieves current booking → Inform customer of their current booking → Ask for new date → Ask for new time → Call tool. The tool UPDATES the existing row, does NOT create new booking. After success, confirm BOTH old and new dates/times to customer."
        }

        instructions = ""
        enabled_tool_names = [tool_name for tool_name in enabled_tools.keys()]

        for tool_name in enabled_tool_names:
            if tool_name in tool_instruction_map:
                instructions += tool_instruction_map[tool_name]

        return instructions
    
    def _build_retrieve_tool(self):
        """Build the retrieve_relevant_context tool schema"""
        return {
            "type": "function",
            "function": {
                "name": "retrieve_relevant_context",
                "description": "Retrieve relevant information from the knowledge base. Use this for questions about products, services, or information that might be in the knowledge base.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query to find relevant information. Be specific and include key terms."
                        },
                        "collection_name": {
                            "type": "string",
                            "description": "The knowledge base collection name (usually provided by system)"
                        },
                        "n_results": {
                            "description": "Number of results to retrieve. Default is 3 for comprehensive results.",
                            "default": 3,
                            "anyOf": [
                                {"type": "integer", "minimum": 1, "maximum": 5},
                                {"type": "string", "pattern": "^\\d+$"}
                            ]
                        }
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                }
            },
        }

    def _build_dynamic_tools(self, enabled_tools):
        """Build tools list based on enabled_tools configuration"""

        # Import the product_api_locator_tool from tools module
        from App.routes.tools.tools import product_api_locator_tool

        # Define all available tool schemas
        tool_schemas = {
            "send_email": send_email_tool,
            "transfer_to_agent_voice": transfer_to_agent_voice_tool,
            "product_api_locator": product_api_locator_tool,
            "collect_travel_booking_info": collect_travel_booking_info_tool,
            "transfer_to_number":transfer_to_number_voice_tool,
            "generate_salesforce_case_ticket": salesforce_ticket_tool,
            # "hangup_call": hangup_voice_call_tool,
        }

        tools = []
        enabled_tool_names = [tool_name for tool_name in enabled_tools.keys()]

        for tool_name in enabled_tool_names:
            if tool_name in tool_schemas:
                tools.append(tool_schemas[tool_name])

        # Always add retrieve tool (optimized with n_results=1 default for speed)
        tools.append(self._build_retrieve_tool())

        return tools


    def _build_dynamic_tools_without_rag(self, enabled_tools):
        """Build tools list based on enabled_tools configuration - excluding retrieve_relevant_context"""

        # Import the product_api_locator_tool from tools module
        from App.routes.tools.tools import product_api_locator_tool

        # Define all available tool schemas (excluding RAG)
        tool_schemas = {
            "send_email": send_email_tool,
            "transfer_to_agent_voice": transfer_to_agent_voice_tool,
            "product_api_locator": product_api_locator_tool,
            "collect_travel_booking_info": collect_travel_booking_info_tool,
            "hangup_call": hangup_voice_call_tool,
            "transfer_to_number": transfer_to_number_voice_tool,
            "book_test_drive": book_test_drive_tool,
            "book_service_appointment": book_service_appointment_tool,
            "reschedule_booking": reschedule_booking_tool,
            "generate_salesforce_case_ticket": salesforce_ticket_tool
        }

        tools = []
        enabled_tool_names = [tool_name for tool_name in enabled_tools.keys()]

        for tool_name in enabled_tool_names:
            if tool_name in tool_schemas:
                tools.append(tool_schemas[tool_name])
                
        tools.append(self._build_retrieve_tool())
        
        if "auto_service_booking_tool_storing_in_excel" in enabled_tool_names:
            tools.append(book_test_drive_tool)       
            tools.append(book_service_appointment_tool)
            tools.append(reschedule_booking_tool)
                
        # Do NOT add retrieve tool - context is already provided via system message
        return tools

    async def _get_context_for_query(self, user_query: str) -> str:
        """Always retrieve context for user query, handle simple queries gracefully"""
        try:
            # Use existing RAG cache mechanism
            import hashlib
            import time as _time
            cache_key = hashlib.md5(f"{user_query.lower()}_{self.kb_name}".encode()).hexdigest()
            cache_ttl = 60  # Cache for 60 seconds within call

            # Check cache first
            if cache_key in self._rag_cache:
                cached_result, cached_time = self._rag_cache[cache_key]
                if _time.time() - cached_time < cache_ttl:
                    logger.info(f"RAG cache hit for query: {user_query[:50]}...")
                    return cached_result
                else:
                    # Cache expired, remove it
                    del self._rag_cache[cache_key]

            # Call RAG with existing logic (45ms average)
            context = await retrieve_relevant_context(user_query, self.kb_name)

            # Cache the result
            self._rag_cache[cache_key] = (context, _time.time())
            logger.debug(f"Cached RAG result for query: {user_query[:50]}...")

            return context if context and context.strip() else ""

        except Exception as e:
            logger.warning(f"RAG call failed for query '{user_query[:50]}': {e}")
            return ""  # Return empty context on failure

    def _format_context_for_llm(self, context: str, user_query: str) -> str:
        """Format context appropriately based on relevance"""
        if not context or len(context.strip()) < 10:
            return ""  # No context to provide

        return f"""
KNOWLEDGE BASE CONTEXT:
{context}

Note: Use this context only if relevant to the user's question. For simple greetings or procedural requests, you may ignore this context and respond naturally.
"""

    async def _process_transcription(self):
        """Process user transcription and generate streaming response"""
        async with self._processing_lock:
            if not self.current_transcription:
                return
                
            user_content = " ".join(self.current_transcription).strip()

            # Store current transcription before clearing
            current_content = self.current_transcription.copy()
            self.current_transcription.clear()

            full_user_content = user_content
            if self.interrupted_message:
                logger.info(f"Processing interrupted conversation - Previous: {self.interrupted_message}, Current: {user_content}")
                self.interrupted_message = ""

            self.conversation_history.append({"role": "user", "content": full_user_content})
            self._trim_conversation_history()

            # Create chat request
            class ChatRequest:
                def __init__(self, messages, language, kb_name):
                    self.messages = messages
                    self.language = language
                    self.kb_name = kb_name

            payload = ChatRequest(
                messages=self.conversation_history,
                language=self.language,
                kb_name=self.kb_name,
            )

            try:
                self.is_speaking = True
                
                # Fillers will be started automatically via time-based trigger
                # No need for RAG query detection since all queries get processing
                
                # Start streaming task
                self._streaming_task = asyncio.create_task(
                    self._process_chat_with_streaming(payload)
                )

                response_content = await self._streaming_task

                # Trim buffers after processing to prevent memory growth
                self._trim_transcription_buffer()

                # Stop filler messages if they were started
                if self._filler_task and not self._filler_done:
                    logger.info("Stopping filler messages - response complete")
                    await self._stop_filler_messages()

                if response_content and not self._should_stop_streaming:
                    self.conversation_history.append(
                        {"role": "assistant", "content": response_content}
                    )
                    self._trim_conversation_history()
                    # Buffer conversation for batch insert at call end instead of individual DB calls
                    conversation_entry = {
                        "db": self.db_session,
                        "user_id": self.user_id,
                        "call_sid": self.call_id,
                        "caller_number": self.session_id,
                        "user_question": full_user_content,
                        "ai_agent_ans": response_content,
                        "communication_type": self.agent_type,
                        "model_context": None,
                        "feedback": 0,
                        "agent_id": self.session_id,
                        "kb_name":self.kb_name[self.kb_name.find('_')+1:],
                        "agent_name":self.agent_name,
                        "tcr_voice_pipeline":False,
                        "language":self.language,
                    }
                    self._conversation_buffer.append(conversation_entry)
                    logger.debug(f"Buffered conversation entry. Total buffered: {len(self._conversation_buffer)}")

            except asyncio.CancelledError:
                logger.info("Streaming was cancelled due to interruption")
                # Make sure to stop filler messages if cancelled
                await self._stop_filler_messages()
            except aiohttp.ClientError as e:
                logger.error(f"Network error in process_transcription: {str(e)}")
                await self._stop_filler_messages()
                if not self._should_stop_streaming:
                    await self.push_frame(TextFrame(text="I'm having network connectivity issues. Please try again in a moment."))
            except json.JSONDecodeError as e:
                logger.error(f"JSON parsing error in process_transcription: {str(e)}")
                await self._stop_filler_messages()
                if not self._should_stop_streaming:
                    await self.push_frame(TextFrame(text="I received an unexpected response. Please try rephrasing your question."))
            except Exception as e:
                logger.error(f"Unexpected error in process_transcription: {str(e)}", exc_info=True)
                await self._stop_filler_messages()
                if not self._should_stop_streaming:
                    await self.push_frame(TextFrame(text="I apologize, but something went wrong. Please try again."))

            finally:
                # Ensure filler messages are stopped and cleanup tasks
                await self._stop_filler_messages()
                if not self._should_stop_streaming:
                    await self.push_frame(LLMFullResponseEndFrame())

                async with self._speech_state_lock:
                    self.is_speaking = False
                    self.user_stopped = False
                    self._should_stop_streaming = False

    async def _handle_interruption(self):
        """Handle AI speech interruption and stop streaming with proper synchronization"""
        is_currently_speaking = await self._safe_speech_state_check("interruption_check")

        if is_currently_speaking:
            # Store the interrupted message
            if self.conversation_history and self.conversation_history[-1]["role"] == "assistant":
                self.interrupted_message = self.conversation_history[-1]["content"]

            # Stop streaming and filler messages immediately
            await self._stop_streaming()
            await self._stop_filler_messages()

            # Stop TTS
            await self.push_frame(TextFrame(text=""))
            await self._safe_speech_state_update(False, "interruption_stop")
            logger.info("AI speech interrupted by user - streaming stopped")

        # Process transcription outside the lock to avoid deadlock
        if self.current_transcription:
            if self._transcription_timeout_task:
                self._transcription_timeout_task.cancel()

            self._transcription_timeout_task = asyncio.create_task(
                self._process_transcription_with_timeout()
            )

    @resilient_handler("I'm having trouble processing your request. Please try again.")
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames"""
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            # IGNORE transcriptions during welcome message to prevent false interruptions
            if self._welcome_message_playing and not self._welcome_message_complete:
                logger.info(f"🔇 Ignoring transcription during welcome message: '{frame.text}'")
                return  # Don't process this transcription at all
            
            self.current_transcription.append(frame.text)
            logger.debug(f"Transcription frame: {frame.text}")

            # If AI is speaking and we get transcription, handle interruption
            is_speaking = await self._safe_speech_state_check("transcription_check")
            should_interrupt = is_speaking and not self.interrupted_message

            if should_interrupt:
                await self._handle_interruption()

            # Process transcription if user has stopped speaking
            is_speaking = await self._safe_speech_state_check("process_check")
            should_process = self.user_stopped and not is_speaking

            if should_process:
                if self._transcription_timeout_task:
                    self._transcription_timeout_task.cancel()
                    self._transcription_timeout_task = None

                self._current_task = asyncio.create_task(self._process_transcription())

        elif isinstance(frame, UserStoppedSpeakingFrame):
            logger.info("User stopped speaking")
            self.user_stopped = True
            self.is_user_speaking = False
            
            # Log user speech end event
            if self.call_log_manager:
                transcription_text = " ".join(self.current_transcription) if self.current_transcription else ""
                self.call_log_manager.log_event("user_speech_end", "User stopped speaking", {
                    "transcription": transcription_text,
                    "transcription_length": len(transcription_text),
                    "always_uses_rag": True  # All queries now use RAG by default
                })
            
            # Ignore VAD/user stop during welcome message to prevent interruption
            if self._welcome_message_playing and not self._welcome_message_complete:
                logger.info("🔇 Ignoring VAD/user stop during welcome message")
                return

            # Cancel any pending timeout task since user definitively stopped
            if self._transcription_timeout_task:
                self._transcription_timeout_task.cancel()
                self._transcription_timeout_task = None
            
            # Start fillers immediately when processing begins (processing typically takes 1000ms+)
            if self.current_transcription:
                try:
                    logger.info("🎵 Starting fillers immediately for processing...")
                    await self._start_filler_messages()
                except Exception as e:
                    logger.warning(f"Failed to start fillers: {e}")
            
            # Process transcription if we have any
            if self.current_transcription:
                self._current_task = asyncio.create_task(self._process_transcription())

        elif isinstance(frame, UserStartedSpeakingFrame):
            import time
            user_start_time = time.time()
            
            # IGNORE user speech during welcome message to prevent false interruptions
            if self._welcome_message_playing and not self._welcome_message_complete:
                logger.info(f"🔇 Ignoring user speech during welcome message at {user_start_time}")
                return  # Don't process this frame at all
            
            logger.info(f"🎤 User started speaking at timestamp {user_start_time}")
            self.is_user_speaking = True
            
            # Log user speech start event
            if self.call_log_manager:
                self.call_log_manager.log_event("user_speech_start", "User started speaking", {
                    "start_timestamp": user_start_time,
                    "is_during_welcome": self._welcome_message_playing and not self._welcome_message_complete
                })
            self.user_stopped = False
            await self.push_frame(TextFrame(text=""))
            
            # Cancel any pending transcription processing
            if self._transcription_timeout_task:
                self._transcription_timeout_task.cancel()
                self._transcription_timeout_task = None
            
            # Handle interruption if AI is speaking
            is_speaking = await self._safe_speech_state_check("user_start_check")
            logger.debug(f"🔍 Speech state check: AI is_speaking={is_speaking}")

            if is_speaking:
                await self._handle_interruption()

        elif isinstance(frame, TTSSpeakFrame):
            import time
            tts_speak_time = time.time()
            await self._safe_speech_state_update(True, "tts_speak")
            logger.info(f"📢 TTSSpeakFrame received at {tts_speak_time}: '{frame.text[:50]}...'")
            
            # Detect welcome message (contains consent text) and mute input during it
            if not self._welcome_message_complete and ("consent" in frame.text.lower() or "recorded" in frame.text.lower()):
                self._welcome_message_playing = True
                logger.info(f"🔇 Welcome message detected - muting user input until complete")
            
            # TTSSpeakFrame already goes to TTS directly - no need to convert to TextFrame
            # Just pass it through to avoid duplicate TTS generation
            await self.push_frame(frame, direction)

        elif isinstance(frame, (TTSStoppedFrame, BotStoppedSpeakingFrame)):
            import time
            tts_stopped_time = time.time()
            frame_type = type(frame).__name__
            logger.info(f"🛑 {frame_type} received at {tts_stopped_time} - Bot finished speaking")
            
            # If welcome message was playing, mark it as complete and unmute input
            if self._welcome_message_playing and not self._welcome_message_complete:
                self._welcome_message_complete = True
                self._welcome_message_playing = False
                logger.info(f"✅ Welcome message complete - user input now ACTIVE")
            
            logger.info(f"🎤 Audio input should now be ACTIVE and ready for user speech")
            await self._safe_speech_state_update(False, "tts_stopped")
            await self.push_frame(frame, direction)

        else:
            await self.push_frame(frame, direction)