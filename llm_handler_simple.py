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
        session_id_ctx=None,
        enabled_tools=None,
        rag_collection_id=None
    ):
        super().__init__()
        
        # Task isolation tracking
        self.task_id = task_id
        
        # Minimal configuration
        self.system_message = system_message
        self.language = language
        self.call_id = call_id
        self.session_id = session_id_ctx or session_id
        self.llm_engine_model = llm_engine_model
        self.groq_client = groq_client
        self.enabled_tools = enabled_tools or []
        self.rag_collection_id = rag_collection_id or ""
        self._rag_cache = {}
        
        # Conversation state - ISOLATED per call instance
        # Each call has its own conversation history with no sharing
        self.conversation_history = [initial_message]
        self.current_transcription = []
        self.user_stopped = False
        self.is_speaking = False
        self.should_hangup = False
        
        # Task management for streaming - per-instance lock
        self._processing_lock = asyncio.Lock()
        self._should_stop_streaming = False
        
        logger.info(f"🔒 SimpleLLMHandler initialized - call_id: {call_id}, task: {self.task_id}")
        
        # Timing metrics for diagnostics
        self._last_chunk_time = None
        self._first_chunk_time = None

    async def query_rag(self, query):
        """Public wrapper: query knowledge base via rag_collection, cached by query."""
        return await self._query_rag(query)

    async def save_conversation_batch(self):
        """Flush buffered conversation_history to Main App so it is not dropped on close."""
        if not self.conversation_history:
            return
        try:
            from clients.main_app_client import MainAppClient

            client = MainAppClient()
            await client.save_conversation_batch(
                session_id=self.session_id,
                call_id=self.call_id,
                messages=list(self.conversation_history),
            )
            logger.info(
                f"💾 save_conversation_batch flushed {len(self.conversation_history)} messages "
                f"(call_id: {self.call_id})"
            )
        except Exception as exc:
            logger.error(f"❌ save_conversation_batch failed for call {self.call_id}: {exc}")

    def _get_tool_definitions(self):
        """Minimum Groq tool schema set: hangup, transfer-to-number, transfer-to-human."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "hangup",
                    "description": "End the call politely when the user says goodbye or wants to hang up.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "transfer-to-number",
                    "description": "Transfer the call to a specific phone number.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "phone_number": {"type": "string", "description": "E.164 phone number to transfer to"}
                        },
                        "required": ["phone_number"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "transfer-to-human",
                    "description": "Transfer the call to a human agent.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
        ]
        if self.enabled_tools:
            tools = [t for t in tools if t["function"]["name"] in self.enabled_tools]
        return tools

    async def _execute_tool_call(self, tool_call):
        """Execute a tool via MainAppClient.execute_tool(); return a spoken-safe string result."""
        try:
            from clients.main_app_client import MainAppClient
            import json as _json

            name = tool_call.function.name
            try:
                args = _json.loads(tool_call.function.arguments or "{}")
            except Exception:
                args = {}

            client = MainAppClient()
            result = await client.execute_tool(name, args, session_id=self.session_id, call_id=self.call_id)

            if name == "hangup":
                self.should_hangup = True

            if isinstance(result, dict):
                return result.get("message") or result.get("result") or "Done."
            if result:
                return str(result)
            return "Done."
        except Exception as exc:
            logger.error(f"❌ execute_tool failed for {tool_call.function.name}: {exc}")
            return "Sorry, I wasn't able to complete that action."

    async def _query_rag(self, query):
        """Query knowledge base via MainAppClient.query_rag(), caching by query text."""
        if not self.rag_collection_id:
            return None
        if query in self._rag_cache:
            return self._rag_cache[query]
        try:
            from clients.main_app_client import MainAppClient

            client = MainAppClient()
            context = await client.query_rag(query, self.rag_collection_id)
            self._rag_cache[query] = context
            return context
        except Exception as exc:
            logger.error(f"❌ query_rag failed: {exc}")
            return None

    def _contains_hangup_phrase(self, text):
        """Detect goodbye / that's all / hang up phrases in user text."""
        if not text:
            return False
        lowered = text.lower()
        phrases = ("goodbye", "good bye", "that's all", "thats all", "hang up", "bye bye", "hangup")
        return any(p in lowered for p in phrases)
    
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

            # Hangup detection on goodbye phrases
            if self._contains_hangup_phrase(user_content):
                self.should_hangup = True

            # RAG injection for this turn only
            rag_context = await self._query_rag(user_content)
            system_content = self.system_message
            if rag_context:
                system_content = f"{self.system_message}\n\nRelevant knowledge base context:\n{rag_context}"

            # Build messages - system + history
            tool_choice = "auto" if self._get_tool_definitions() else "none"
            messages = [
                {"role": "system", "content": system_content}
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
    
    _HANGUP_PHRASES = ("goodbye", "that's all", "thats all", "hang up", "hangup")

    def _is_hangup_utterance(self, text: str) -> bool:
        low = (text or "").lower()
        return any(p in low for p in self._HANGUP_PHRASES)
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if self._is_hangup_utterance(getattr(frame, "text", "") or ""):
            self._should_stop_streaming = True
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

