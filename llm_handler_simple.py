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
    EndFrame,
)
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection

logger = logging.getLogger(__name__)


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
        agent_config=None,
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
        self.agent_config = agent_config or {}
        self.enabled_tools = self.agent_config.get("enabled_tools") or ["hangup", "transfer_to_number", "transfer_to_human"]
        self.rag_collection_id = self.agent_config.get("rag_collection_id")
        self._rag_cache = {}
        self.call_should_end = False
        self._flush_turn_count = 0
        self._flush_every_n_turns = 6

        # Groq tools schema built from enabled_tools
        self.tools = self._build_tools_schema()
        
        # Conversation state - ISOLATED per call instance
        # Each call has its own conversation history with no sharing
        self.conversation_history = [initial_message]
        self.current_transcription = []
        self.user_stopped = False
        self.is_speaking = False
        
        # Task management for streaming - per-instance lock
        self._processing_lock = asyncio.Lock()
        self._should_stop_streaming = False
        
        logger.info(f"🔒 SimpleLLMHandler initialized - call_id: {call_id}, task: {self.task_id}")
        
        # Timing metrics for diagnostics
        self._last_chunk_time = None
        self._first_chunk_time = None

    def _build_tools_schema(self):
        """Build the Groq `tools` schema list from enabled_tools in agent_config."""
        all_tools = {
            "hangup": {
                "type": "function",
                "function": {
                    "name": "hangup",
                    "description": "End the call gracefully when the user says goodbye or wants to hang up.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "reason": {"type": "string", "description": "Reason for ending the call"}
                        },
                        "required": [],
                    },
                },
            },
            "transfer_to_number": {
                "type": "function",
                "function": {
                    "name": "transfer_to_number",
                    "description": "Transfer the call to a specific phone number.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "phone_number": {"type": "string", "description": "Destination phone number"}
                        },
                        "required": ["phone_number"],
                    },
                },
            },
            "transfer_to_human": {
                "type": "function",
                "function": {
                    "name": "transfer_to_human",
                    "description": "Transfer the call to a human agent.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "department": {"type": "string", "description": "Department to transfer to"}
                        },
                        "required": [],
                    },
                },
            },
        }
        return [all_tools[name] for name in self.enabled_tools if name in all_tools]

    async def flush_conversation(self, session_id=None):
        """Flush buffered conversation_history to Main App and clear the buffer."""
        sid = session_id or self.session_id
        if not self.conversation_history:
            return
        try:
            from clients.main_app_client import MainAppClient
            main_app_client = MainAppClient()
            await main_app_client.save_conversation_batch(sid, list(self.conversation_history))
            self.conversation_history.clear()
            self._flush_turn_count = 0
            logger.info(f"[CALL:{self.call_id}] 📤 Flushed conversation history for session {sid}")
        except Exception as e:
            logger.error(f"[CALL:{self.call_id}] Failed to flush conversation history: {e}")

    def get_conversation_history(self):
        """Return current buffered conversation history (used at call teardown)."""
        return list(self.conversation_history)

    async def _query_rag_context(self, user_content: str):
        """Query RAG/knowledge base for the current turn, with an in-memory cache.

        Skips the RAG call entirely when rag_collection_id is empty/None, and
        caches results per normalized query text within this call/session to
        avoid duplicate lookups (per agent_config.rag_collection_id).
        """
        if not self.rag_collection_id:
            return None
        cache_key = user_content.strip().lower()
        if cache_key in self._rag_cache:
            logger.info(f"[CALL:{self.call_id}] RAG cache hit for query")
            return self._rag_cache[cache_key]
        try:
            from clients.main_app_client import MainAppClient
            main_app_client = MainAppClient()
            rag_result = await main_app_client.query_rag(
                query=user_content, collection_id=self.rag_collection_id
            )
            context = (rag_result or {}).get("context") if isinstance(rag_result, dict) else rag_result
            self._rag_cache[cache_key] = context
            return context
        except Exception as e:
            logger.error(f"[CALL:{self.call_id}] RAG query failed: {e}")
            return None

    async def _execute_tool_call(self, tool_call):
        """Execute a Groq tool call via MainAppClient and return a natural-language result."""
        tool_name = tool_call.function.name
        try:
            import json as _json
            arguments = _json.loads(tool_call.function.arguments or "{}")
        except Exception:
            arguments = {}

        try:
            from clients.main_app_client import MainAppClient
            main_app_client = MainAppClient()
            result = await main_app_client.execute_tool(self.session_id, tool_name, arguments)
        except Exception as e:
            logger.error(f"[CALL:{self.call_id}] execute_tool failed for {tool_name}: {e}")
            result = None

        if tool_name == "hangup":
            self.call_should_end = True

        if isinstance(result, dict):
            return result.get("message") or result.get("result") or "Okay."
        if isinstance(result, str):
            return result
        return "Okay."
    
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
            
            # RAG: inject knowledge base context for this turn if configured
            user_text = user_content
            rag_context = await self._query_rag_context(user_text)
            turn_system_message = self.system_message
            if rag_context:
                turn_system_message = (
                    f"{self.system_message}\n\nRelevant knowledge base context:\n{rag_context}"
                )

            # Build messages - system + history
            messages = [
                {"role": "system", "content": turn_system_message},
            ] + [
                m for m in self.conversation_history if m.get("role") != "system"
            ]

            # Call Groq with tools + tool_choice="auto" so the model can invoke
            # hangup / transfer_to_number / transfer_to_human instead of emitting
            # raw JSON to the transcript.
            tool_response = await self.groq_client.chat.completions.create(
                model=self.llm_engine_model,
                messages=messages,
                tools=self.tools,
                tool_choice="auto",
                max_tokens=500,
            )
            tool_message = tool_response.choices[0].message
            tool_calls = getattr(tool_message, "tool_calls", None)

            if tool_calls:
                # Buffer the user's turn before handling tool calls so persistence
                # captures the full exchange.
                self.conversation_history.append({"role": "user", "content": user_text})
                # Never forward raw tool_call JSON/XML to TTS - execute the tool
                # and only speak the resulting natural-language text.
                for tool_call in tool_calls:
                    result_text = await self._execute_tool_call(tool_call)
                    self.conversation_history.append(
                        {"role": "assistant", "content": result_text}
                    )
                    await self.push_frame(TTSSpeakFrame(result_text), FrameDirection.DOWNSTREAM)

                if self.call_should_end:
                    # Hangup tool invoked (or goodbye intent handled by the tool):
                    # wait for the final TTS frame to finish, then signal the
                    # pipeline/websocket to end the call gracefully. agent_creation.py's
                    # websocket_endpoint watches call_should_end (not just
                    # UserStoppedSpeakingFrame) to close the call after the bot
                    # finishes speaking.
                    await self.push_frame(TTSStoppedFrame(), FrameDirection.DOWNSTREAM)
                    await self.push_frame(BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
                    await self.flush_conversation()
                    logger.info(
                        f"[CALL:{self.call_id}] 📴 Hangup tool triggered - call will end after final TTS"
                    )

                self._flush_turn_count += 1
                if self._flush_turn_count >= self._flush_every_n_turns:
                    await self.flush_conversation()
                return

            _legacy_messages = [
                {"role": "system", "content": self.system_message}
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
                    max_tokens=500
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

