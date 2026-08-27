"""
Simplified LLM Handler - Pure LLM Response Only
Minimal code focused solely on LLM streaming responses

ISOLATION MODEL:
- Each handler instance is isolated per call
- Complete isolation of conversation history between calls
- No shared state across different call instances
- Async-safe processing with asyncio locks per instance
"""

import asyncio
import logging
import time
from pipecat.frames.frames import (
    Frame,
    TextFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    BotStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.frames.frames import EndFrame
import json
from clients.main_app_client import MainAppClient, CallTerminationReason

logger = logging.getLogger(__name__)

# ==================== TOOL DEFINITIONS ====================
DEFAULT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "hangup",
            "description": "End the call/conversation, e.g. when the user says goodbye or asks to end the call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Reason for ending the call"}
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "transfer_to_number",
            "description": "Transfer the call to a specific phone number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "phone_number": {"type": "string", "description": "The phone number to transfer to"}
                },
                "required": ["phone_number"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "transfer_to_human",
            "description": "Transfer the call to a human agent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "department": {"type": "string", "description": "Department to transfer to, if known"}
                },
                "required": []
            }
        }
    }
]


class SimpleLLMHandler(FrameProcessor):
    """
    Pure LLM Handler - Only handles LLM responses
    - Transcription input
    - Streaming LLM responses
    - No tools, no DB, no RAG, no config
    """
    
    def __init__(
        self,
        system_message,
        language,
        initial_message,
        call_id,
        user_id,
        session_id,
        agent_name,
        agent_type,
        llm_engine_model,
        groq_client,
        is_ui_mode=False,
        task_id=None,
        rag_collection_id=None,
        enabled_tools=None
    ):
        super().__init__()
        
        # Task isolation tracking
        self.task_id = task_id
        
        # Minimal configuration
        self.system_message = system_message
        self.language = language
        self.call_id = call_id
        self.session_id = session_id
        self.llm_engine_model = llm_engine_model
        self.groq_client = groq_client

        # Hangup / termination state
        self._should_hangup = False
        self._pending_termination_reason = None
        self.main_app_client = MainAppClient()

        # RAG / tools configuration from Main App
        self.rag_collection_id = rag_collection_id
        self.tool_definitions = enabled_tools if enabled_tools else DEFAULT_TOOLS
        self._rag_cache = {}

        # Conversation persistence
        self.conversation_history = []
        self._unflushed_history = []
        self._history_flush_threshold = 6

    async def flush_history(self):
        """Flush any buffered conversation history to Main App."""
        if not self._unflushed_history:
            return
        batch = list(self._unflushed_history)
        self._unflushed_history = []
        try:
            await self.main_app_client.save_conversation_batch(
                self.session_id, self.call_id, batch
            )
        except Exception as e:
            logger.warning(f"save_conversation_batch failed for session {self.session_id}: {e}")
            # Put entries back so they are not silently lost
            self._unflushed_history = batch + self._unflushed_history

    async def _record_turn(self, role, content):
        """Append a turn to conversation history and flush when threshold reached."""
        entry = {"role": role, "content": content, "timestamp": time.time()}
        self.conversation_history.append(entry)
        self._unflushed_history.append(entry)
        if len(self._unflushed_history) >= self._history_flush_threshold:
            await self.flush_history()

    async def _get_rag_context(self, user_content):
        """Fetch RAG context for the user query, caching by normalized query."""
        if not self.rag_collection_id:
            return None
        normalized_query = (user_content or "").strip().lower()
        if not normalized_query:
            return None
        if normalized_query in self._rag_cache:
            return self._rag_cache[normalized_query]
        try:
            rag_result = await self.main_app_client.query_rag(
                normalized_query, self.rag_collection_id, session_id=self.session_id
            )
            context = rag_result.get("context") if isinstance(rag_result, dict) else rag_result
            self._rag_cache[normalized_query] = context
            return context
        except Exception as e:
            logger.warning(f"RAG query failed for session {self.session_id}: {e}")
            return None
        self.rag_collection_id = rag_collection_id
        self._rag_cache = {}
        enabled_tool_names = set(enabled_tools or [])
        if enabled_tool_names:
            self.tools = [t for t in DEFAULT_TOOLS if t["function"]["name"] in enabled_tool_names]
        else:
            self.tools = DEFAULT_TOOLS
        self._main_app_client = MainAppClient()
        self.should_hangup = False

        # Conversation state - ISOLATED per call instance
        # Each call has its own conversation history with no sharing
        self.conversation_history = [initial_message]
        self.current_transcription = []
        self.user_stopped = False
        self.is_speaking = False
        self._history_buffer = []
        self._flush_threshold = 6

        # Task management for streaming - per-instance lock
        self._processing_lock = asyncio.Lock()
        self._should_stop_streaming = False
        
        logger.info(f"🔒 SimpleLLMHandler initialized - call_id: {call_id}, task: {self.task_id}")
        
        # Timing metrics for diagnostics
        self._last_chunk_time = None
        self._first_chunk_time = None

    async def _query_rag_context(self, user_content):
        """Query RAG/knowledge base for this turn, cached by normalized query."""
        if not self.rag_collection_id:
            return None
        cache_key = user_content.strip().lower()
        if cache_key in self._rag_cache:
            return self._rag_cache[cache_key]
        try:
            rag_result = await self._main_app_client.query_rag(user_content, self.rag_collection_id)
            context = rag_result.get("context") if isinstance(rag_result, dict) else rag_result
            self._rag_cache[cache_key] = context
            return context
        except Exception as e:
            logger.error(f"query_rag failed for session {self.session_id}: {e}")
            return None

    async def _execute_tool_call(self, tool_call):
        """Execute a tool call via MainAppClient and return the tool result message."""
        tool_name = tool_call.function.name
        try:
            tool_args = json.loads(tool_call.function.arguments or "{}")
        except Exception:
            tool_args = {}

        if tool_name == "hangup":
            self.should_hangup = True
            result = {"status": "ok", "message": "Call will end after this response."}
        elif tool_name == "transfer_to_number":
            result = await self._main_app_client.execute_tool("transfer_to_number", tool_args, self.session_id)
            self.should_hangup = True
        elif tool_name == "transfer_to_human":
            result = await self._main_app_client.execute_tool("transfer_to_human", tool_args, self.session_id)
            self.should_hangup = True
        else:
            result = await self._main_app_client.execute_tool(tool_name, tool_args, self.session_id)

        return {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": tool_name,
            "content": json.dumps(result) if not isinstance(result, str) else result,
        }

    def _buffer_history(self, entry):
        """Buffer a conversation entry and flush when threshold reached."""
        self._history_buffer.append(entry)
        if len(self._history_buffer) >= self._flush_threshold:
            asyncio.create_task(self.flush_history())

    async def flush_history(self):
        """Flush buffered conversation history to Main App."""
        if not self._history_buffer:
            return
        batch = self._history_buffer[:]
        self._history_buffer.clear()
        try:
            await self._main_app_client.save_conversation_batch(self.session_id, self.call_id, batch)
        except Exception as e:
            logger.error(f"save_conversation_batch failed for session {self.session_id}: {e}")
    
    async def _process_transcription(self):
        """Process user input and stream LLM response"""
        lock_wait_start = time.time()
        async with self._processing_lock:
            lock_wait_ms = (time.time() - lock_wait_start) * 1000
            if lock_wait_ms > 10:  # Only log if significant wait
                logger.info(f"[CALL:{self.call_id}] 🔒 LOCK_WAIT: {lock_wait_ms:.2f}ms (task:{self.task_id})")
            
            if not self.current_transcription:
                return
            
            user_content = " ".join(self.current_transcription).strip()
            self.current_transcription.clear()
            
            if not user_content:
                return
            
            transcription_start = time.time()
            logger.info(f"💬 User (task {self.task_id}): {user_content}")
            
            # Add to history
            self.conversation_history.append({"role": "user", "content": user_content})
            
            # RAG injection for this turn only (skipped if rag_collection_id is empty)
            rag_context = await self._query_rag_context(user_content)

            # Build messages - system + history
            messages = [
                {"role": "system", "content": self.system_message}
            ]
            if rag_context:
                messages.append({"role": "system", "content": f"Relevant knowledge base context:\n{rag_context}"})
            messages += [
            ] + self.conversation_history
            
            try:
                self.is_speaking = True
                
                # Stream LLM response
                llm_request_start = time.time()
                response = self.groq_client.chat.completions.create(
                    messages=messages,
                    model=self.llm_engine_model,
                    stream=True,
                    temperature=0.7,
                    tools=self.tool_definitions, tool_choice="auto", max_tokens=500
                )
                
                # Collect and stream response in sentences
                collected_content = []
                sentence_buffer = []
                chunk_count = 0
                self._first_chunk_time = None
                self._last_chunk_time = time.time()
                
                for chunk in response:
                    if self._should_stop_streaming:
                        break
                    
                    if chunk.choices[0].delta.content:
                        current_time = time.time()
                        
                        # Track first chunk latency (time to first token)
                        if self._first_chunk_time is None:
                            self._first_chunk_time = current_time
                            first_token_ms = (current_time - llm_request_start) * 1000
                            logger.info(f"[CALL:{self.call_id}] 🧠 LLM_FIRST_CHUNK: {first_token_ms:.2f}ms (task:{self.task_id})")
                        
                        # Track chunk interval
                        chunk_interval_ms = (current_time - self._last_chunk_time) * 1000
                        if chunk_interval_ms > 200:  # Log slow chunks
                            logger.warning(f"[CALL:{self.call_id}] ⚡ CHUNK_INTERVAL: {chunk_interval_ms:.2f}ms SLOW (task:{self.task_id})")
                        
                        self._last_chunk_time = current_time
                        chunk_count += 1
                        
                        content = chunk.choices[0].delta.content
                        collected_content.append(content)
                        sentence_buffer.append(content)
                        
                        # Send complete sentences
                        buffered_text = "".join(sentence_buffer)
                        if any(buffered_text.endswith(p) for p in (".", "?", "!", "\n")):
                            text_to_send = buffered_text.strip()
                            if text_to_send:
                                await self.push_frame(TextFrame(text=text_to_send + " "))
                            sentence_buffer = []
                
                # Send remaining text
                if sentence_buffer and not self._should_stop_streaming:
                    text_to_send = "".join(sentence_buffer).strip()
                    if text_to_send:
                        await self.push_frame(TextFrame(text=text_to_send))
                
                # Log streaming stats
                if self._first_chunk_time:
                    streaming_duration_ms = (time.time() - self._first_chunk_time) * 1000
                    logger.info(f"[CALL:{self.call_id}] 📊 LLM_STREAMING: {streaming_duration_ms:.2f}ms ({chunk_count} chunks) (task:{self.task_id})")
                
                # Save to history (isolated per call)
                final_response = "".join(collected_content)
                if final_response and not self._should_stop_streaming:
                    self.conversation_history.append({"role": "assistant", "content": final_response})
                    logger.info(f"🤖 Assistant (task {self.task_id}): {final_response[:100]}...")
                
            except Exception as e:
                logger.error(f"❌ LLM Error: {e}")
                await self.push_frame(TextFrame(text="I apologize, but I'm having trouble processing that."))
            
            finally:
                self.is_speaking = False
                self.user_stopped = False
                self._should_stop_streaming = False
    
    async def _handle_interruption(self):
        """Stop LLM streaming and bot speech when user interrupts"""
        if self.is_speaking:
            interrupt_start = time.time()
            logger.info("⚠️ Stopping bot immediately for user priority")
            self._should_stop_streaming = True
            self.is_speaking = False
            interrupt_ms = (time.time() - interrupt_start) * 1000
            logger.info(f"[CALL:{self.call_id}] ⚠️ INTERRUPTION_HANDLED: {interrupt_ms:.2f}ms (task:{self.task_id})")
            # Don't clear current_transcription - user's speech must be processed
    
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames - transcription in, LLM response out"""
        await super().process_frame(frame, direction)
        
        # User transcription
        if isinstance(frame, TranscriptionFrame):
            # ALWAYS capture user transcription - it's important
            self.current_transcription.append(frame.text)
            
            # If bot is speaking, interrupt immediately to prioritize user
            if self.is_speaking:
                logger.info("⚠️ User interrupted bot - stopping bot speech immediately")
                await self._handle_interruption()
            
            # If user has already stopped speaking, process transcription immediately
            elif self.user_stopped and self.current_transcription:
                logger.info("⚡ Transcription arrived after user stopped - processing immediately")
                asyncio.create_task(self._process_transcription())
        
        # User stopped speaking - process transcription
        elif isinstance(frame, UserStoppedSpeakingFrame):
            logger.info("🎤 User stopped")
            self.user_stopped = True
            
            if self.current_transcription:
                asyncio.create_task(self._process_transcription())
        
        # User started speaking - interrupt if needed and prepare for new input
        elif isinstance(frame, UserStartedSpeakingFrame):
            logger.info("🎤 User started speaking")
            self.user_stopped = False
            
            # Clear any old transcriptions to start fresh
            self.current_transcription.clear()
            
            # Interrupt bot immediately if it's speaking
            if self.is_speaking:
                await self._handle_interruption()
        
        # TTS state tracking
        elif isinstance(frame, TTSSpeakFrame):
            self.is_speaking = True
            await self.push_frame(frame, direction)
        
        elif isinstance(frame, (TTSStoppedFrame, BotStoppedSpeakingFrame)):
            self.is_speaking = False
            await self.push_frame(frame, direction)
        
        # Pass through other frames
        else:
            await self.push_frame(frame, direction)
    
    def get_conversation_history(self):
        """Get conversation history"""
        return self.conversation_history

