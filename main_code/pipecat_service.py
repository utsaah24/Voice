import asyncio
from functools import partial
import os
import sys
import re
import time
import traceback
from datetime import datetime  

import aiohttp
from dotenv import load_dotenv
from groq import Groq
from App.services.groq_client_service import get_groq_client
from App.db.repositories.agent_model_repo import get_agent_model_by_session_id
from App.services.call_log_manager import CallLogManager, CallLogEvents
from App.models.agent_models import (
    AzureSTTConfig,
    AzureTTSConfig,
    CartesiaTTSConfig,
    DeepgramSTTConfig,
    DeepgramTTSConfig,
    ElevenLabsTTSConfig,
    GladiaSTTConfig,
    GoogleSTTConfig,
    GoogleTTSConfig,
    OpenAITTSConfig,
    PlayHTTTSConfig,
    STTType,
    TTSType,
    WhisperSTTConfig,
    GroqSTTConfig,
    BotnoiTTSConfig,
)
from App.routes.agent.botnoi_service import BotnoiTTSService
from App.routes.agent.base_models import AgentConfig, ChatbotConfig, Providers, MultiLingualConfig,TwilioConfig
from App.routes.agent.chat_service import ChatRequest, process_chat
from App.routes.agent.filler_messages import FILLER_MESSAGES, action_indicators, question_indicators, short_phrases, simple_responses, call_termination_phrases
from App.routes.agent.llm_handler import VLMLLMHandler
from App.routes.agent.tagalog_llmhandler import TagalogLLMHandler
from App.routes.agent.voice_agent_tools import hangup_voice_call
from App.routes.chat_agent.chat_base_model import EmailConfig, FullChatbotConfig, WhatsAppConfig
from App.routes.tools.tools_repo import get_tools_by_ids
from App.services.search_services import (
    insert_conversation_history,
)
from pipecat.audio.filters.noisereduce_filter import NoisereduceFilter
from pipecat.services.groq.stt import GroqSTTService
from pipecat.transports.network.fastapi_websocket import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.serializers.twilio import TwilioFrameSerializer

from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.services.google.stt import GoogleSTTService
from pipecat.services.google.tts import GoogleTTSService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.services.gladia.stt import GladiaSTTService
from pipecat.services.playht.tts import PlayHTTTSService
from App.services.tts_warmup import warm_up_tts_with_timeout
from pipecat.services.azure.stt import AzureSTTService
from pipecat.services.azure.tts import AzureTTSService
from pipecat.processors.filters.stt_mute_filter import STTMuteFilter, STTMuteConfig, STTMuteStrategy

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from App.services.voice_runtime_pool import (
    get_cached_config,
    get_pooled_stt,
    get_pooled_tts,
    get_vad_singleton,
    get_smart_turn_singleton,
)
from pipecat.frames.frames import (
    EndFrame,
    UserStoppedSpeakingFrame,
    TranscriptionFrame,
    Frame,
    TextFrame,
    TTSSpeakFrame,
    LLMFullResponseEndFrame,
    EndTaskFrame
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.transcriptions.language import Language
from pipecat.processors.user_idle_processor import UserIdleProcessor
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams, VADState
from pipecat.audio.filters.noisereduce_filter import NoisereduceFilter

load_dotenv(override=True)
from App.routes.agent.voice_agent_log_config import voice_agent_logger as logger
from App.routes.tools.voice_summary_service import trigger_voice_call_summary, VoiceCallMetadata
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

)

import random

BOTNOI_BASE_URL = os.getenv("BOTNOI_BASE_URL")


class SerializableFrameFilter(FrameProcessor):
    """Filter out frames that are not serializable by ProtobufFrameSerializer"""
    
    def __init__(self):
        super().__init__()
        # List of frame types that are not serializable
        self.non_serializable_frames = {
            StartInterruptionFrame,
            # Add other non-serializable frame types here if needed
        }
    
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        
        # Filter out non-serializable frames going downstream to the serializer
        if direction == FrameDirection.DOWNSTREAM and type(frame) in self.non_serializable_frames:
            logger.debug(f"Filtering non-serializable frame: {type(frame).__name__}")
            return
        
        await self.push_frame(frame, direction)

def create_tts_service(tts_config: TTSType, agent_language: str):
    # Initialize botnoi_lang with a default value to prevent UnboundLocalError
    botnoi_lang = Language.EN  # Default fallback
    
    if agent_language == "thai":
        lang = Language.TH
        azure_lang = Language.TH_TH
        botnoi_lang = Language.TH
    elif agent_language == "lao":
        lang = Language.LO
        azure_lang = Language.LO_LA
        botnoi_lang = Language.LO
    elif agent_language == "mandarin":
        lang = Language.ZH
        azure_lang = Language.ZH_CN
        botnoi_lang = Language.ZH  
    elif agent_language == "burmese":
        lang = Language.MY
        azure_lang = Language.MY_MM
        botnoi_lang = Language.MY
    elif agent_language == "malay":
        lang = Language.MS
        botnoi_lang = Language.MS  
    elif agent_language == "japanese":
        lang = Language.JA
        azure_lang = Language.JA_JP
        botnoi_lang = Language.JA 
    elif agent_language == "indonesian":
        lang = Language.ID
        azure_lang = Language.ID_ID
        botnoi_lang = Language.ID
    elif agent_language == "spanish":
        lang = Language.ES
        azure_lang = Language.ES_ES
        botnoi_lang = Language.ES
    elif agent_language == "filipino":
        lang  = Language.FIL
        azure_lang = Language.FIL_PH
        botnoi_lang = Language.FIL
    elif agent_language == "bengali":
        lang = Language.BN
        azure_lang = Language.BN_IN
    else:
        lang = Language.EN
        azure_lang = Language.EN_US
        botnoi_lang = Language.EN
 
    """Factory for TTS services using discriminated union."""
    if isinstance(tts_config, ElevenLabsTTSConfig):
        return ElevenLabsTTSService(
            api_key=tts_config.api_key,
            voice_id=tts_config.voice_id,
            model="eleven_flash_v2_5",  # Use latest turbo model for lower latency
            enable_ssml_parsing=False,  # Disable SSML for faster processing
            optimize_streaming_latency=4,  # Enable maximum streaming optimization
            output_format="pcm_16000",  # Use efficient PCM format
            stability=0.35,
            similarity_boost=0.75,
            style=0.5,
            use_speaker_boost=True,
            speed=1.05,
            
        )
    elif isinstance(tts_config, DeepgramTTSConfig):
        return DeepgramTTSService(api_key=tts_config.api_key)
    
    elif isinstance(tts_config, OpenAITTSConfig):
        return OpenAITTSService(
            api_key=tts_config.api_key,
            voice=tts_config.voice_id,
        )
    elif isinstance(tts_config, CartesiaTTSConfig):
        return CartesiaTTSService(
            api_key=tts_config.api_key,
            voice_id=tts_config.voice_id,  
            model="sonic-2",  # Use latest Sonic-2 model for best performance
            sample_rate=16000,  # Match system sample rate for efficiency
            encoding="pcm_s16le",  # Efficient PCM encoding for real-time streaming
            speed="slow",  # Options: "slowest", "slow", "normal", "fast", "fastest" or float -1.0 to 1.0
            emotion=["positivity:highest", "curiosity:high"], # Can add emotions like ["positivity:high", "curiosity"]
            
        )
    elif isinstance(tts_config, PlayHTTTSConfig):
        return PlayHTTTSService()
    elif isinstance(tts_config, GoogleTTSConfig):
        return GoogleTTSService(
            credentials_path="credentials-google/credentials.json",
            voice_id=tts_config.voice_name,
            params=GoogleTTSService.InputParams(language=lang)
        )
    elif isinstance(tts_config, AzureTTSConfig):
        return AzureTTSService(
            api_key=tts_config.api_key,
            region=tts_config.region,
            voice=tts_config.voice,
            params=AzureTTSService.InputParams(
                language=azure_lang,
                rate=tts_config.rate,
                style=tts_config.style
            )
        )
    elif isinstance(tts_config, BotnoiTTSConfig):
        # Convert speaker to int if it's a string (handles database JSON storage)
        speaker = tts_config.speaker
        if isinstance(speaker, str):
            try:
                speaker = int(speaker)
            except (ValueError, TypeError):
                logger.warning(f"Invalid speaker value '{speaker}', using None")
                speaker = None
        
        # Normalize speed_control: ensure it's None if not explicitly set (optional parameter)
        # This handles cases where speed_control might be 0, empty string, or other falsy values
        speed_control = tts_config.speed_control
        if speed_control is None:
            speed_control = None  # Explicitly None - optional parameter
        elif isinstance(speed_control, (int, float)):
            # Only use if it's a valid numeric value
            speed_control = float(speed_control)
        else:
            # Invalid value - treat as None (optional, don't use)
            logger.debug(f"speed_control has invalid type/value '{speed_control}' (type: {type(speed_control)}), treating as None (optional)")
            speed_control = None
        
        logger.info(f"Creating BotnoiTTS with speaker={speaker}, language={botnoi_lang}, speed_control={speed_control}")
        
        return BotnoiTTSService(
            websocket_url=BOTNOI_BASE_URL,
            speaker=speaker,
            language=botnoi_lang,  # Pass language cleanly here
            speed_control=speed_control  # Pass speed_control (None if not wanted, or numeric value if set)
        )
    else:
        raise ValueError(f"Unsupported TTS provider: {tts_config.provider}")


def create_stt_service(stt_config: STTType, agent_language: str):
    """Factory for STT services using discriminated union."""

    if agent_language == "thai":
        lang = Language.TH
        azure_lang = Language.TH_TH
        botnoi_lang = Language.TH
    elif agent_language == "lao":
        lang = Language.LO
        azure_lang = Language.LO_LA
        botnoi_lang = Language.LO
    elif agent_language == "mandarin":
        lang = Language.ZH
        azure_lang = Language.ZH_CN
    elif agent_language == "burmese":
        lang = Language.MY
        azure_lang = Language.MY_MM
        botnoi_lang = Language.MY
    elif agent_language == "malay":
        lang = Language.MS
    elif agent_language == "japanese":
        lang = Language.JA
        azure_lang = Language.JA_JP
    elif agent_language == "indonesian":
        lang = Language.ID
        azure_lang = Language.ID_ID
        botnoi_lang = Language.ID
    elif agent_language == "spanish":
        lang = Language.ES
        azure_lang = Language.ES_ES
        botnoi_lang = Language.ES
    elif agent_language == "filipino":
        lang  = Language.FIL
        azure_lang = Language.FIL_PH
        botnoi_lang = Language.FIL
    elif agent_language == "bengali":
        lang = Language.BN
        azure_lang = Language.BN_IN
    else:
        lang = Language.EN
        azure_lang = Language.EN_US
        botnoi_lang = Language.EN
    

    if isinstance(stt_config, DeepgramSTTConfig):
        return DeepgramSTTService(
            api_key=stt_config.api_key, 
            language=lang, 
            punctuate=True,
            # Performance optimizations for faster startup and response
            model="nova-3",  # Latest low-latency model
            smart_format=False,  # Keep disabled for latency
            interim_results=True,  # Enable interim results for faster response
            endpointing=150,  # More aggressive endpointing for faster finalization
            vad_events=True,  # Enable VAD events for better performance
            encoding="linear16",  # Use efficient encoding
            sample_rate=16000,  # Match system sample rate
            channels=1,  # Mono audio for faster processing
            utterance_end_ms=150  # Aggressive utterance-end to finalize sooner
        )
    elif isinstance(stt_config, WhisperSTTConfig):
        return WhisperSTTService(
            api_key=stt_config.api_key,
            model=stt_config.model,
            base_url=stt_config.base_url,
        )
    elif isinstance(stt_config, GroqSTTConfig):
        return GroqSTTService(api_key=stt_config.api_key, language=lang)
    elif isinstance(stt_config, GladiaSTTConfig):
        return GladiaSTTService(api_key=stt_config.api_key)
    elif isinstance(stt_config, GoogleSTTConfig):
        return GoogleSTTService(credentials_path="credentials-google/credentials.json",
                                params=GoogleSTTService.InputParams(languages=[lang], enable_interim_results=False, enable_automatic_punctuation=False))
                                
    elif isinstance(stt_config, AzureSTTConfig):
        return AzureSTTService(
            api_key=stt_config.api_key,
            region=stt_config.region,
            language=azure_lang
        )
    else:
        raise ValueError(f"Unsupported STT provider: {stt_config.provider}")




    
    
    
def convert_db_response_to_chatbot_config(db_response: dict) -> ChatbotConfig:
    # Log TTS config for debugging
    tts_config_raw = db_response.get("text_to_speech_engine", {})
    logger.debug(f"Raw TTS config from DB: {tts_config_raw}")
    
    try:
        config = ChatbotConfig(
            welcome_message=db_response["welcome_message"],
            agent_name=db_response["agent_name"],
            agent_type=db_response["agent_type"],
            language=db_response["agent_language"],
            providers=Providers(
                tts=db_response["text_to_speech_engine"],
                stt=db_response["speech_to_text_engine"],
                llm=db_response["llm_engine"],
            ),
            agent_config=AgentConfig(
                system_prompt=db_response["behavior_prompt"],
                tools=db_response["tools"],
                chroma_query_collection=db_response["kb_name"],
        ),
        twilio_config=TwilioConfig(
            twilio_account_sid= "dummy",
            twilio_auth_token= "dummy",
            twilio_phone_number= "dummy"
                ),
        multilingual_config=db_response["multilingual_config"]
        )
        # Log parsed TTS config
        if isinstance(config.providers.tts, BotnoiTTSConfig):
            logger.info(f"Parsed BotnoiTTSConfig - speaker: {config.providers.tts.speaker}, speed_control: {config.providers.tts.speed_control}")
        return config
    except Exception as e:
        logger.error(f"Error parsing TTS config: {e}, raw config: {tts_config_raw}")
        raise

class LLMHandler(FrameProcessor):
    # Filler timing configuration (aligned with VLM handler defaults)
    FILLER_MESSAGE_INTERVAL = 6.0  # Seconds between filler messages
    FILLER_MIN_RUNTIME = 0.5       # Ensure fillers audible for at least 500ms
    def __init__(
        self,
        system_message,
        db_session,  # NOTE: Kept in signature for compatibility, but NOT stored to prevent leaks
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
        is_ui_mode=False  # UI-optimized buffering mode
    ):
        super().__init__()
        self.transcription = []
        self.current_transcription = []
        self.user_stopped = False
        self.conversation_history = [initial_message]
        self.is_ui_mode = is_ui_mode  # Store UI mode flag
        self._processing_lock = asyncio.Lock()
        self._current_task = None
        self.system_message = system_message
        self.kb_name = kb_name
        self.language = language
        # REMOVED: self.db_session = db_session - No longer store session to prevent connection leak
        # Instead, create short-lived sessions when needed for DB operations
        self.user_id = user_id
        self.enabled_tools = enabled_tools
        self.call_id = call_id
        self.session_id = session_id
        self.agent_type = agent_type
        self.agent_name=agent_name
        self.llm_engine = llm_engine
        self.is_speaking = False
        self.interrupted_message = ""
        self._filler_done = False  # Allow filler messages to start for new calls
        self._filler_task = None  # Track filler task
        self._filler_paused = False  # Track if filler is paused
        # Add these new flags for better transcription handling
        self.is_user_speaking = False
        self._transcription_timeout_task = None
        self._filler_message_index = 0  # Track which filler message to use next
        self._streaming_task = None  # Track streaming task for interruption
        self._filler_started_ts = 0.0  # Track when filler started to ensure minimum audibility
        self._last_filler_message = ""  # Track last filler to avoid repeats

        # Call state management - ensure clean state for each call
        self._call_start_time = None
        self._is_call_active = False

        # Conversation history buffer for batch insert at call end
        self._conversation_buffer = []

        # Track tools used during the call for summary
        self.tools_used = []

        # Voice summary tracking
        self._voice_summary_scheduled = False
        self._voice_summary_task = None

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

        # Reset conversation history to clean state
        self.conversation_history = [system_msg] if system_msg else []
        self.transcription = []
        self.current_transcription = []
        self.user_stopped = False
        self.is_speaking = False
        self.interrupted_message = ""
        self._filler_done = False  # Allow filler messages to start for new calls
        self._filler_task = None
        self._filler_paused = False
        self.is_user_speaking = False
        self._transcription_timeout_task = None
        self._filler_message_index = 0
        self._streaming_task = None  # Track streaming task for interruption

        # Clear conversation buffer for new call
        self._conversation_buffer = []

        # Reset voice summary scheduling
        self._voice_summary_scheduled = False
        if self._voice_summary_task and not self._voice_summary_task.done():
            self._voice_summary_task.cancel()
        self._voice_summary_task = None

        # Cancel any existing timeout tasks
        if self._transcription_timeout_task and not self._transcription_timeout_task.done():
            self._transcription_timeout_task.cancel()

        logger.info(f"Call {call_id} initialized with clean state")

    async def end_call(self):
        """Mark the current call as ended and batch insert conversation history"""
        logger.info(f"🔍 DEBUG: end_call() method entered for call {self.call_id}")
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

                    # Create short-lived session for batch insert
                    from App.db.database import SessionLocal
                    async with SessionLocal() as db:
                        for entry in self._conversation_buffer:
                            # Add db session to each entry for insert
                            entry_with_db = {"db": db, **entry}
                            await insert_conversation_history(**entry_with_db)
                        # Session automatically closed by async context manager

                    logger.info(f"Batch conversation insert took {(time.time() - start_time) * 1000:.2f}ms for {len(self._conversation_buffer)} entries")
                    self._conversation_buffer.clear()
                except Exception as e:
                    logger.error(f"Error in batch conversation insert: {str(e)}")

            # Cleanup any remaining tasks properly
            logger.info(f"Starting task cleanup for call {self.call_id}...")
            if self._transcription_timeout_task and not self._transcription_timeout_task.done():
                self._transcription_timeout_task.cancel()
            if self._filler_task and not self._filler_task.done():
                self._filler_task.cancel()
            if self._streaming_task and not self._streaming_task.done():
                self._streaming_task.cancel()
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
            asyncio.create_task(trigger_voice_call_summary(call_metadata, delay_minutes=2))
            logger.info(f"Voice call summary triggered for call {self.call_id}")

        except Exception as e:
            logger.error(f"Error preparing voice call summary metadata: {e}")

    def _schedule_voice_summary_trigger(self):
        """Schedule voice summary trigger with delay to avoid multiple triggers"""
        try:
            logger.info(f"_schedule_voice_summary_trigger called for call {self.call_id}")

            if self._voice_summary_scheduled:
                logger.info(f"Voice summary already scheduled for call {self.call_id}, skipping")
                return  # Already scheduled

            self._voice_summary_scheduled = True
            logger.info(f"Scheduling voice summary trigger for call {self.call_id}")

            async def delayed_voice_summary():
                try:
                    logger.info(f"Starting delayed voice summary for call {self.call_id}")
                    # Wait for 30 seconds after last conversation activity
                    await asyncio.sleep(30)
                    if self._is_call_active:
                        logger.info(f"Call {self.call_id} still active after 30s, triggering voice summary now")
                        try:
                            call_duration = asyncio.get_event_loop().time() - (self._call_start_time or 0)
                            conversation_buffer_copy = self._conversation_buffer.copy() if self._conversation_buffer else []
                            await self._trigger_voice_call_summary(call_duration, conversation_buffer_copy)
                        except Exception as e:
                            logger.error(f"Error in delayed voice summary trigger: {e}")
                    else:
                        logger.info(f"Call {self.call_id} already ended, skipping delayed voice summary")
                except Exception as e:
                    logger.error(f"Error in delayed_voice_summary function: {e}")

            # Cancel existing task if any
            if self._voice_summary_task and not self._voice_summary_task.done():
                logger.info(f"Cancelling existing voice summary task for call {self.call_id}")
                self._voice_summary_task.cancel()

            # Create new task
            logger.info(f"Creating voice summary task for call {self.call_id}")
            self._voice_summary_task = asyncio.create_task(delayed_voice_summary())

        except Exception as e:
            logger.error(f"Error in _schedule_voice_summary_trigger for call {self.call_id}: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")

    async def _send_filler_messages(self, user_content, language):
        """Send filler messages with standardized timing and variety"""
        try:
            logger.info(f"Starting filler messages for language: {language}")

            while not self._filler_done:
                # Check if paused (for tool operations)
                if self._filler_paused:
                    await asyncio.sleep(0.2)  # Short sleep while paused
                    continue

                # Use different filler messages in rotation
                messages = FILLER_MESSAGES.get(language, FILLER_MESSAGES["english"])
                try:
                    import random as _rand
                    if messages:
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

                logger.info(f"Sending filler message: '{message}'")
                await self.push_frame(TextFrame(text=message))

                # Standardized interval to avoid overly frequent fillers
                await asyncio.sleep(self.FILLER_MESSAGE_INTERVAL)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Error in filler messages: {str(e)}")

    async def _start_filler_messages(self, language: str, immediate_text_from_user: str = ""):
        """Start filler messages, sending the first one immediately."""
        # De-duplicate: don't start if already running
        if self._filler_task and not self._filler_task.done() and not self._filler_done:
            logger.debug("Filler already running; skipping restart")
            return
        await self._stop_filler_messages()  # Ensure any previous task is stopped
        self._filler_done = False
        self._filler_started_ts = 0.0
        try:
            import time as _time
            self._filler_started_ts = _time.monotonic()
        except Exception:
            self._filler_started_ts = 0.0

        # Launch the background loop
        self._filler_task = asyncio.create_task(
            self._send_filler_messages(user_content=immediate_text_from_user, language=language)
        )

        # Send the first filler immediately to avoid perceived delay
        try:
            messages = FILLER_MESSAGES.get(language, FILLER_MESSAGES["english"])
            import random as _rand
            if messages:
                candidates = [m for m in messages if m != getattr(self, "_last_filler_message", "")]
                if not candidates:
                    candidates = messages
                message = _rand.choice(candidates)
                self._last_filler_message = message
            else:
                message = ""
            logger.info(f"Sending filler message: '{message}' (immediate)")
            await self.push_frame(TextFrame(text=message))
        except Exception as e:
            logger.warning(f"Failed to send immediate filler message: {e}")

    def _split_into_sentences(self, text):
        """Split text into sentences for better speech flow"""
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    async def _process_transcription_with_timeout(self):
        """Process transcription with optimal delay for completeness vs speed"""
        try:
            # Small delay to ensure complete transcription - optimized for performance
            await asyncio.sleep(0.05)  # Reduced to 50ms for best balance
            if self.current_transcription:  # Check if we still have content
                await self._process_transcription()
        except asyncio.CancelledError:
            # If cancelled, still try to process what we have
            if self.current_transcription:
                await self._process_transcription()

    async def _stop_filler_messages(self):
        """Safely stop filler messages, enforcing a minimum audible runtime."""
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
        if self._filler_task and not self._filler_task.done():
            self._filler_task.cancel()
            try:
                await self._filler_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        self._filler_task = None
        self._filler_started_ts = 0.0

    async def _pause_filler_messages(self):
        """Temporarily pause filler messages for tool operations"""
        if self._filler_task and not self._filler_task.done():
            # Set flag to pause but don't cancel the task
            self._filler_paused = True

    async def _resume_filler_messages(self):
        """Resume filler messages after tool operations"""
        self._filler_paused = False
        
    def _should_use_filler_messages(self, user_content):
        """Determine if filler messages should be used based on user input"""
        logger.debug(f"DEBUG: _should_use_filler_messages called with: '{user_content}'")
        user_content_lower = user_content.lower().strip()

        logger.debug(f"DEBUG: user_content_lower: '{user_content_lower}'")
        logger.debug(f"Checking filler logic for: '{user_content}' (length: {len(user_content)})")

        # Multilingual simple acknowledgments that don't need filler messages

        # Check if the entire message is just a simple response
        if user_content_lower in simple_responses:
            logger.debug(f"Message in simple_responses: {user_content_lower}")
            return False

        # Multilingual short phrases that don't need processing time

        if user_content_lower in short_phrases:
            logger.debug(f"Message in short_phrases: {user_content_lower}")
            return False

        # Check if message is very short (likely just acknowledgment)
        words = user_content_lower.split()
        if len(words) <= 2 and any(word in simple_responses for word in words):
            logger.debug(f"Short message with simple words: {user_content_lower}")
            return False

        # If it contains question words or action requests, use filler
        if any(indicator in user_content_lower for indicator in question_indicators + action_indicators):
            logger.debug(f"Found question/action indicator in: {user_content_lower}")
            return True

        # If message is longer than 5 words, likely needs processing
        if len(words) > 5:
            logger.debug(f"Long message (>5 words): {len(words)} words")
            return True

        # Default to no filler for short, simple messages
        logger.debug(f"No filler needed for short message: {user_content_lower}")
        return False

    async def _process_transcription(self):
        print("DEBUG: _process_transcription method called!!!")
        logger.debug("DEBUG: _process_transcription method called")
        try:
            async with self._processing_lock:
                logger.debug(f"DEBUG: current_transcription length: {len(self.current_transcription)}")
                if not self.current_transcription:
                    logger.debug("DEBUG: No current transcription, returning")
                    return
                user_content = " ".join(self.current_transcription).strip()
                logger.debug(f"DEBUG: user_content: '{user_content}'")

            # Store current transcription before clearing
            current_content = self.current_transcription.copy()
            self.current_transcription.clear()

            full_user_content = user_content
            if self.interrupted_message:
                logger.info(f"Processing interrupted conversation - Previous: {self.interrupted_message}, Current: {user_content}")
                full_user_content = f"{user_content}"
                self.interrupted_message = ""

            self.conversation_history.append({"role": "user", "content": full_user_content})

            payload = ChatRequest(
                messages=self.conversation_history,
                language=self.language,
                kb_name=self.kb_name,
            )

            # Re-enable filler messages now that Qdrant performance is fixed
            logger.debug(f"DEBUG: About to check filler for: '{user_content}'")
            should_use_filler = self._should_use_filler_messages(user_content)
            logger.debug(f"DEBUG: Filler decision: {should_use_filler} for '{user_content[:50]}...'")
            logger.debug(f"Filler message decision for '{user_content[:50]}...': {should_use_filler}")

            if should_use_filler:
                await self._stop_filler_messages()  # Ensure any previous task is stopped
                self._filler_done = False
                self._filler_task = asyncio.create_task(self._send_filler_messages(user_content=user_content, language=self.language))

            try:
                response_data = await process_chat(
                    payload, system_message=self.system_message, llm_engine=self.llm_engine,
                    call_sid=self.call_id, enabled_tools=self.enabled_tools, frame_processor=self
                )

                # Track any tools that were called
                if hasattr(response_data, 'tools_called') and response_data.tools_called:
                    self.tools_used.extend(response_data.tools_called)

                # Stop filler messages if they were started, but give them time to play
                if should_use_filler:
                    # Give filler messages a chance to be heard before stopping them
                    await asyncio.sleep(1.0)  # Let filler messages play for at least 1 second
                    await self._stop_filler_messages()


                response_sentences = self._split_into_sentences(response_data.response)
                # Ensure any running filler is stopped before assistant starts speaking
                try:
                    await self._stop_filler_messages()
                except Exception:
                    pass
                self.is_speaking = True

                for sentence in response_sentences:
                    await self.push_frame(TextFrame(text=sentence))

                self.conversation_history.append(
                    {"role": "assistant", "content": response_data.response}
                )

                # Buffer conversation for batch insert at call end instead of individual DB calls
                # NOTE: Do NOT include db_session in buffer - create fresh session when inserting
                conversation_entry = {
                    "user_id": self.user_id,
                    "call_sid": self.call_id,
                    "caller_number": self.session_id,  # Use a placeholder for outbound calls
                    "user_question": full_user_content,
                    "ai_agent_ans": response_data.response,
                    "communication_type": self.agent_type,
                    "model_context": None,
                    "feedback": 0,
                    "agent_id": self.session_id,  # This should be the agent's session_id
                    "kb_name":{self.kb_name[self.kb_name.find('_')+1:]},
                    "agent_name":self.agent_name,
                    "tcr_voice_pipeline":False,
                    "language":self.language,
                }
                self._conversation_buffer.append(conversation_entry)
                logger.debug(f"Buffered conversation entry. Total buffered: {len(self._conversation_buffer)}")

                # Schedule voice summary trigger after conversation activity
                self._schedule_voice_summary_trigger()

            except Exception as e:
                logger.error(f"Error in process_transcription: {str(e)}")
                if should_use_filler:
                    await self._stop_filler_messages()
                await self.push_frame(TextFrame(text="I apologize, but something went wrong. Please try again."))

            finally:
                # Only stop filler messages if they were actually started and we're not in an error state
                if should_use_filler and not self._filler_done:
                    await self._stop_filler_messages()
                await self.push_frame(LLMFullResponseEndFrame())
                self.is_speaking = False
                self.user_stopped = False
        except Exception as e:
            logger.error(f"Exception in _process_transcription: {str(e)}")

    async def _handle_interruption(self):
        """Handle AI speech interruption and ensure transcription is processed"""
        if self.is_speaking:
            # Store the interrupted message
            if self.conversation_history and self.conversation_history[-1]["role"] == "assistant":
                self.interrupted_message = self.conversation_history[-1]["content"]
            
            # Stop TTS and filler messages immediately
            await self.push_frame(TextFrame(text=""))
            await self._stop_filler_messages()
            self.is_speaking = False
            logger.info("AI speech interrupted by user")
            
            # If we have accumulated transcription, process it after a short delay
            if self.current_transcription:
                # Cancel any existing timeout task
                if self._transcription_timeout_task:
                    self._transcription_timeout_task.cancel()
                
                # Set a timeout to process transcription if user stops speaking
                self._transcription_timeout_task = asyncio.create_task(
                    self._process_transcription_with_timeout()
                )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            self.current_transcription.append(frame.text)
            logger.debug(f"Transcription frame: {frame.text}")

            # If AI is speaking and we get transcription, handle interruption
            if self.is_speaking and not self.interrupted_message:
                await self._handle_interruption()

            # Process transcription if user has stopped speaking
            if self.user_stopped and not self.is_speaking:
                # Cancel any pending timeout task
                if self._transcription_timeout_task:
                    self._transcription_timeout_task.cancel()
                    self._transcription_timeout_task = None
                
                # Process transcription synchronously instead of creating async task
                await self._process_transcription()

        elif isinstance(frame, UserStoppedSpeakingFrame):
            logger.info("User stopped speaking")
            self.user_stopped = True
            self.is_user_speaking = False
            
            # Cancel any pending timeout task since user definitively stopped
            if self._transcription_timeout_task:
                self._transcription_timeout_task.cancel()
                self._transcription_timeout_task = None
            
            # On VAD stop: start filler immediately if likely to need processing
            if self.current_transcription:
                try:
                    preview_text = " ".join(map(str, self.current_transcription)).strip()
                    should_use_filler = self._should_use_filler_messages(preview_text)
                    if should_use_filler:
                        await self._start_filler_messages(language=self.language, immediate_text_from_user=preview_text)
                except Exception as e:
                    logger.debug(f"Filler decision on VAD stop failed: {e}")

            # Process transcription if we have any
            if self.current_transcription:
                # Process transcription synchronously instead of creating async task
                await self._process_transcription()

        elif isinstance(frame, UserStartedSpeakingFrame):
            logger.info("User started speaking")
            self.is_user_speaking = True
            self.user_stopped = False
            await self.push_frame(TextFrame(text=""))
            
            # Cancel any pending transcription processing
            if self._transcription_timeout_task:
                self._transcription_timeout_task.cancel()
                self._transcription_timeout_task = None
            
            # Handle interruption if AI is speaking
            if self.is_speaking:
                await self._handle_interruption()

        elif isinstance(frame, TTSSpeakFrame):
            self.is_speaking = True
            await self.push_frame(frame, direction)

        elif isinstance(frame, TTSStoppedFrame):
            self.is_speaking = False
            await self.push_frame(frame, direction)

        else:
            await self.push_frame(frame, direction)



async def handle_user_idle(processor, retry_count, language, call_id=None, enabled_tools_data=None):
    if retry_count == 1:
        await processor.push_frame(TextFrame(text=call_termination_phrases[language][0]))
        return True
    elif retry_count == 2:
        await processor.push_frame(TextFrame(text=call_termination_phrases[language][1]))
        return True  
    else:
        await processor.push_frame(TextFrame(text=call_termination_phrases[language][2]))

        await asyncio.sleep(2.0)
        
                
        if enabled_tools_data and enabled_tools_data.get("hangup_call") and call_id:
            # Track hangup tool usage
            if hasattr(processor, 'tools_used'):
                processor.tools_used.append("hangup_voice_call")

            hangup_voice_call(
                call_sid=call_id,
                twilio_account_sid=enabled_tools_data["hangup_call"]["twilio_account_sid"],
                twilio_auth_token=enabled_tools_data["hangup_call"]["twilio_auth_token"],
            )
        else:
            await processor.push_frame(EndTaskFrame(), FrameDirection.UPSTREAM)
            
        return False
    

# Run the bot with twilio voice
async def run_bot_call_voice(
    websocket_client, tenant_id, stream_sid, session_id, call_id, db_session, call_log_manager=None
):
    try:
        
        stt_mute_filter = STTMuteFilter(
            config=STTMuteConfig(strategies={ STTMuteStrategy.FUNCTION_CALL,}))
        
        # Prefer cached config warmed at dial time
        cfg_cached = get_cached_config(session_id)
        if cfg_cached:
            config = cfg_cached
            config_data = await get_agent_model_by_session_id(
                db=db_session, agent_model_session_id=session_id
            )  # still needed for language/tool ids
        else:
            config_data = await get_agent_model_by_session_id(
                db=db_session, agent_model_session_id=session_id
            )
            if not config_data:
                logger.error(f"No config found for session_id: {session_id}")
                return None
            config = convert_db_response_to_chatbot_config(config_data)
        

        if not config_data:
            logger.error(f"No config found for session_id: {session_id}")
            return None

        # config already set (cached or fresh)

        # CRITICAL: Synchronously warm BM25 index to prevent first-query delays
        if config.agent_config.chroma_query_collection:
            from App.services.index_warming import ensure_collection_warmed
            await ensure_collection_warmed(config.agent_config.chroma_query_collection)
            logger.info(f"✅ BM25 index warmed for collection: {config.agent_config.chroma_query_collection}")

        enabled_tools_data = await get_tools_by_ids(db=db_session, tool_ids=config.agent_config.tools, tenant_id=tenant_id)
        
        # Configure VAD parameters for Twilio calls with Smart Turn v3 optimization
        from pipecat.audio.vad.silero import SileroVADAnalyzer
        from pipecat.audio.vad.vad_analyzer import VADParams

        def _make_vad():
            return SileroVADAnalyzer(
                sample_rate=16000,
                params=VADParams(
                    confidence=0.6,
                    start_secs=0.15,
                    stop_secs=0.5,
                    min_volume=0.15,
                ),
            )
        vad_analyzer = get_vad_singleton(_make_vad)

        # Initialize Smart Turn v3 analyzer for advanced turn detection with shorter end-of-turn
        def _make_smart_turn():
            try:
                return LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=0.5, pre_speech_ms=0.0, max_duration_secs=8.0))
            except Exception:
                return LocalSmartTurnAnalyzerV3()
        turn_analyzer = get_smart_turn_singleton(_make_smart_turn)
        
        user_idle = UserIdleProcessor(
            callback=partial(
                handle_user_idle, 
                language=config_data["agent_language"],
                call_id=call_id,
                enabled_tools_data=enabled_tools_data
            ),
            timeout=10.0
        )
        
        transport = FastAPIWebsocketTransport(
            websocket=websocket_client,
            params=FastAPIWebsocketParams(
                audio_out_enabled=True,
                audio_in_filter=None,
                add_wav_header=False,
                vad_enabled=True,
                vad_analyzer=vad_analyzer,
                vad_audio_passthrough=True,
                turn_analyzer=turn_analyzer,  # Add Smart Turn v3 analyzer
                serializer=TwilioFrameSerializer(stream_sid),
            ),
        )

        # Consume pooled STT/TTS if available to avoid fresh handshakes
        stt = get_pooled_stt(session_id) or create_stt_service(config.providers.stt, agent_language=config.language)
        tts = get_pooled_tts(session_id) or create_tts_service(config.providers.tts, agent_language=config.language)

        # Do not pre-warm here; warmups must occur pre-dial in speak_with_agent.py
        if config.language=="filipino" :
            llm_handler = TagalogLLMHandler(
                system_message=config.agent_config.system_prompt,
                kb_name=config.agent_config.chroma_query_collection,
                language=config.language,
                initial_message={"role": "assistant", "content": config.welcome_message},
                call_id=call_id,
                user_id=tenant_id,
                session_id=session_id,
                db_session=db_session,
                agent_type=config.agent_type,
                agent_name=config.agent_name,
                llm_engine=config.providers.llm,
                enabled_tools=enabled_tools_data,
                openai_client= None,
                call_log_manager=call_log_manager                
            )
        elif config.providers.llm.provider == "VLM":
            llm_handler = VLMLLMHandler(
                system_message=config.agent_config.system_prompt,
                kb_name=config.agent_config.chroma_query_collection,
                language=config.language,
                initial_message={"role": "assistant", "content": config.welcome_message},
                call_id=call_id,
                user_id=tenant_id,
                session_id=session_id,
                db_session=db_session,
                agent_type=config.agent_type,
                agent_name=config.agent_name,
                llm_engine=config.providers.llm,
                enabled_tools=enabled_tools_data,
                groq_client = get_groq_client(api_key=config.providers.llm.api_key),
                call_log_manager=call_log_manager
            )
        else:
            llm_handler = LLMHandler(
            system_message=config.agent_config.system_prompt,
            kb_name=config.agent_config.chroma_query_collection,
            language=config.language,
            initial_message={"role": "assistant", "content": config.welcome_message},
            call_id=call_id,
            user_id=tenant_id,
            session_id=session_id,
            db_session=db_session,
            agent_type=config.agent_type,
            agent_name=config.agent_name,
            llm_engine=config.providers.llm,
            enabled_tools=enabled_tools_data,
            call_log_manager=call_log_manager
        )

        # Initialize clean call state for each new call
        llm_handler.start_new_call(call_id, session_id)

        pipeline = Pipeline(
            [
                transport.input(),
                stt,
                stt_mute_filter,
                user_idle,
                llm_handler,
                tts,
                transport.output(),
            ]
        )

        task = PipelineTask(pipeline, params=PipelineParams(allow_interruptions=True))

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            logger.info("NEW CLIENT CONNECTED at {current_time} ")

            # IMMEDIATE TTS re-warm to eliminate first-speech delay
            try:
                logger.info("🔥 Re-warming TTS for immediate call start...")
                # Use a very short dummy text and discard output
                dummy_text = "Hi"
                if hasattr(tts, 'run_tts'):
                    # Pipecat TTS services have run_tts method
                    async for _ in tts.run_tts(dummy_text):
                        # Consume first chunk and break - just warming the pipeline
                        break
                logger.info("✅ TTS re-warmed successfully")
            except Exception as e:
                logger.warning(f"⚠️ TTS re-warm failed: {e}, continuing anyway")

            # Now speak the actual welcome message - should be fast
            await task.queue_frame(TTSSpeakFrame(text=config.welcome_message))

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info("CLIENT DISCONNECTED")
            # Clean up call state before canceling task
            try:
                logger.info("Starting end_call() cleanup...")
                await llm_handler.end_call()
                logger.info("end_call() completed successfully")
            except Exception as e:
                logger.error(f"Error in end_call(): {e}")

            try:
                await task.cancel()
                logger.info("Task cancellation completed")
            except Exception as e:
                logger.error(f"Error canceling task: {e}")

        runner = PipelineRunner(handle_sigint=False)

        return task, runner

    except Exception as e:
        logger.error(f"Error in run_bot_call_voice: {e}")
        return None
    

async def run_bot_voice_ui(
    websocket_client, tenant_id, stream_sid, session_id, call_id, db_session, call_log_manager=None
):
    try:
        logger.info(f"Starting voice UI bot - session_id: {session_id}, tenant_id: {tenant_id}, call_id: {call_id}")
        
        stt_mute_filter = STTMuteFilter(
    config=STTMuteConfig(strategies={
        STTMuteStrategy.FUNCTION_CALL,
    })
)

        start_time = time.time()
        config_data = await get_agent_model_by_session_id(
            db=db_session, agent_model_session_id=session_id
        )
        logger.info(f"DB call get_agent_model_by_session_id took {(time.time() - start_time) * 1000:.2f}ms")

        user_idle = UserIdleProcessor(
            callback=partial(handle_user_idle, language=config_data["agent_language"]),
            timeout=10.0,
            language=config_data["agent_language"]
        )

        if not config_data:
            logger.error(f"No config found for session_id: {session_id}")
            return None

        config = convert_db_response_to_chatbot_config(config_data)

        # CRITICAL: Synchronously warm BM25 index to prevent first-query delays
        if config.agent_config.chroma_query_collection:
            from App.services.index_warming import ensure_collection_warmed
            await ensure_collection_warmed(config.agent_config.chroma_query_collection)
            logger.info(f"✅ BM25 index warmed for collection: {config.agent_config.chroma_query_collection}")

        start_time = time.time()
        enabled_tools_data = await get_tools_by_ids(db=db_session, tool_ids=config.agent_config.tools, tenant_id=tenant_id)
        logger.info(f"DB call get_tools_by_ids took {(time.time() - start_time) * 1000:.2f}ms")

        # Configure VAD parameters for web UI with Smart Turn v3 optimization
        from pipecat.audio.vad.silero import SileroVADAnalyzer
        from pipecat.audio.vad.vad_analyzer import VADParams

        vad_analyzer = SileroVADAnalyzer(
            sample_rate=16000,
            params=VADParams(
                confidence=0.6,     # Higher confidence to reduce false detections
                start_secs=0.15,    # Wait longer before declaring speech start
                stop_secs=0.5,      # Faster end-of-speech detection for immediate fillers
                min_volume=0.15     # Higher threshold to filter out noise
            )
        )

        # Initialize Smart Turn v3 analyzer for advanced turn detection with shorter end-of-turn
        try:
            # Prefer ~1.0s end-of-turn so fillers/responses start faster
            turn_analyzer = LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=0.5, pre_speech_ms=0.0, max_duration_secs=8.0))
            logger.info("Smart Turn configured with stop_secs=1.0s for Web UI")
        except Exception:
            # Fallback if this build doesn't accept params
            turn_analyzer = LocalSmartTurnAnalyzerV3()
            logger.warning("Smart Turn parameters not supported; using defaults for Web UI")
        
        # Updated transport configuration for web UI compatibility
        transport = FastAPIWebsocketTransport(
            websocket=websocket_client,
            params=FastAPIWebsocketParams(
                audio_out_enabled=True,
                audio_out_sample_rate=16000,
                audio_out_channels=1,
                audio_in_enabled=True,
                audio_in_sample_rate=16000,
                audio_in_channels=1,
                add_wav_header=True,
                vad_enabled=True,
                vad_analyzer=vad_analyzer,
                audio_in_filter=None,
                vad_audio_passthrough=True,
                turn_analyzer=turn_analyzer,  # Add Smart Turn v3 analyzer
                serializer=ProtobufFrameSerializer(),
            ),
        )

        stt = create_stt_service(config.providers.stt, agent_language=config.language)

        # Use configured TTS provider (ElevenLabs/etc)
        print(f"Using configured TTS: {config.providers.tts.provider}")
        tts = create_tts_service(config.providers.tts, agent_language=config.language)
        
        warmup_text = config.welcome_message[:50] if len(config.welcome_message) > 50 else "Hello"
        await warm_up_tts_with_timeout(tts, warmup_text, timeout=2.0)

        print(f"llm provider: {config.providers.llm}")
        if config.language == "filipino":
            llm_handler = TagalogLLMHandler(
                system_message=config.agent_config.system_prompt,
                kb_name=config.agent_config.chroma_query_collection,
                language=config.language,
                initial_message={"role": "assistant", "content": config.welcome_message},
                call_id=call_id,
                user_id=tenant_id,
                session_id=session_id,
                db_session=db_session,
                agent_type=config.agent_type,
                agent_name=config.agent_name,
                llm_engine=config.providers.llm,
                enabled_tools=enabled_tools_data,
                openai_client= None,
                is_ui_mode=True,  # Enable UI-optimized buffering
                call_log_manager=call_log_manager
            )
        elif config.providers.llm.provider == "VLM":
            llm_handler = VLMLLMHandler(
                system_message=config.agent_config.system_prompt,
                kb_name=config.agent_config.chroma_query_collection,
                language=config.language,
                initial_message={"role": "assistant", "content": config.welcome_message},
                call_id=call_id,
                user_id=tenant_id,
                session_id=session_id,
                db_session=db_session,
                agent_type=config.agent_type,
                agent_name=config.agent_name,
                llm_engine=config.providers.llm,
                enabled_tools=enabled_tools_data,
                groq_client = get_groq_client(api_key=config.providers.llm.api_key),
                is_ui_mode=True,  # Enable UI-optimized buffering
                call_log_manager=call_log_manager
            )
        else:
            llm_handler = LLMHandler(
            system_message=config.agent_config.system_prompt,
            kb_name=config.agent_config.chroma_query_collection,
            language=config.language,
            initial_message={"role": "assistant", "content": config.welcome_message},
            call_id=call_id,
            user_id=tenant_id,
            session_id=session_id,
            db_session=db_session,
            agent_type=config.agent_type,
            agent_name=config.agent_name,
            llm_engine=config.providers.llm,
            enabled_tools=enabled_tools_data,
            is_ui_mode=True,  # Enable UI-optimized buffering
            call_log_manager=call_log_manager
        )

        # Initialize clean call state for each new call
        llm_handler.start_new_call(call_id, session_id)

        # Add serializable frame filter for web UI to prevent serialization errors
        serializable_filter = SerializableFrameFilter()

        pipeline = Pipeline(
            [
                transport.input(),
                stt,
                stt_mute_filter,
                user_idle,
                llm_handler,
                tts,
                serializable_filter,  # Filter non-serializable frames before output
                transport.output(),
            ]
        )

        task = PipelineTask(pipeline, params=PipelineParams(allow_interruptions=True))

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            import time
            connect_time = time.time()
            logger.info(f"NEW CLIENT CONNECTED at timestamp {connect_time}")
            logger.info(f"🎤 Audio pipeline READY - waiting for user speech input")
            
            # Log client connection
            if call_log_manager:
                await call_log_manager.log_event_async("client_connected", "Client connected to voice UI", {
                    "connect_timestamp": connect_time,
                    "session_id": session_id,
                    "call_id": call_id,
                    "tenant_id": tenant_id
                }, critical=True)
            
            await task.queue_frame(TTSSpeakFrame(text=config.welcome_message))
            welcome_queued_time = time.time()
            logger.info(f"📢 Welcome message queued at {welcome_queued_time} ('{config.welcome_message[:50]}...')")
            
            # Log welcome message
            if call_log_manager:
                await call_log_manager.log_event_async("welcome_message", "Welcome message queued", {
                    "welcome_text": config.welcome_message,
                    "queued_timestamp": welcome_queued_time
                })

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info("CLIENT DISCONNECTED")
            
            # Log client disconnection
            if call_log_manager:
                await call_log_manager.log_event_async("client_disconnected", "Client disconnected from voice UI", {
                    "disconnect_timestamp": time.time(),
                    "session_id": session_id,
                    "call_id": call_id,
                    "tenant_id": tenant_id
                }, critical=True)
            
            # Clean up call state before canceling task
            try:
                logger.info("Starting end_call() cleanup...")
                await llm_handler.end_call()
                logger.info("end_call() completed successfully")
            except Exception as e:
                logger.error(f"Error in end_call(): {e}")

            try:
                await task.cancel()
                logger.info("Task cancellation completed")
            except Exception as e:
                logger.error(f"Error canceling task: {e}")
            await llm_handler.end_call()
            
            # Finalize call log
            if call_log_manager:
                call_log_manager.end_call()
                conversation_summary = llm_handler.get_conversation_summary() if hasattr(llm_handler, 'get_conversation_summary') else {}
                await call_log_manager.finalize_call_log(conversation_summary)
                await call_log_manager.cleanup()
            
            await task.cancel()

        runner = PipelineRunner(handle_sigint=False)

        return task, runner

    except Exception as e:
        logger.error(f"Error in run_bot_voice_ui: {e}")
        return None