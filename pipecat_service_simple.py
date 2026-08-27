"""
Simplified Pipecat Service - Static Configuration
Removes all DB dependencies and uses hardcoded config for testing

ISOLATION MODEL:
- Each call runs as an isolated async task
- Complete resource isolation: separate pipeline, handlers, sessions
- No shared mutable state between calls
- Async-safe CallManager for coordination
"""

import asyncio
import os
from dotenv import load_dotenv
from pipecat.frames.frames import Frame, TextFrame
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.transports.network.fastapi_websocket import FastAPIWebsocketTransport, FastAPIWebsocketParams
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask, PipelineParams
import logging
from pipecat.services.groq.stt import GroqSTTService
from pipecat.transcriptions.language import Language
from pipecat.audio.filters.noisereduce_filter import NoisereduceFilter
from latency_tracker import CallLatencyLogger
from clients.main_app_client import MainAppClient
import time

logger = logging.getLogger(__name__)

load_dotenv()

# ==================== STATIC CONFIGURATION ====================

STATIC_CONFIG = {
    "system_prompt": "You are a helpful AI assistant. Be concise and friendly.",
    "welcome_message": "Hello, You can ask me anything. I am here to help you.",
    "language": "english",
    "agent_name": "AI Assistant",
    "agent_type": "inbound",
    "llm_config": {
        "provider": "groq",
        "model": "llama-3.3-70b-versatile",
        "api_key": os.getenv("GROQ_API_KEY")
    },
    "tts_config": {
        "provider": "elevenlabs",
        "voice_id": "21m00Tcm4TlvDq8ikWAM"  # Rachel voice
    },
    "stt_config": {
        "provider": "elevenlabs"
    }
}


# ==================== SIMPLIFIED TTS SERVICE ====================

def create_simple_tts(aiohttp_session):
    """Create a simple TTS service with static config"""
    from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
    
    return ElevenLabsTTSService(
        aiohttp_session=aiohttp_session,
        api_key=os.getenv("ELEVENLABS_API_KEY"),
        voice_id=STATIC_CONFIG["tts_config"]["voice_id"]
    )


# ==================== SIMPLIFIED STT SERVICE ====================

def create_simple_stt(aiohttp_session):
    """Create a simple STT service with static config"""
    from pipecat.services.elevenlabs.stt import ElevenLabsSTTService
    
    # return ElevenLabsSTTService(
    #     aiohttp_session=aiohttp_session,
    #     api_key=os.getenv("ELEVENLABS_API_KEY")
    # )
    
    return GroqSTTService(api_key=os.getenv("GROQ_API_KEY"), language=Language.EN)


# ==================== SIMPLIFIED LLM SERVICE ====================

def create_simple_llm():
    """Create a simple LLM service with static config"""
    from groq import Groq
    
    return Groq(api_key=os.getenv("GROQ_API_KEY"))


# ==================== SIMPLIFIED BOT RUNNER ====================

async def run_bot_call_voice(
    websocket_client,
    tenant_id,
    stream_sid,
    session_id,
    call_id
):
    """
    Voice bot runner - loads dynamic agent config from Main App per session.
    Each call runs in complete isolation with dedicated resources.
    """
    try:
        task_id = id(asyncio.current_task())

        main_app_client = MainAppClient()
        agent_config = None
        try:
            agent_config = await main_app_client.get_agent_config(session_id)
        except Exception as e:
            logger.error(f"get_agent_config failed for session {session_id}: {e}")
            if os.getenv("ENVIRONMENT") == "development":
                logger.warning(f"Falling back to STATIC_CONFIG for session {session_id} (development only)")
                agent_config = None
            else:
                logger.error(f"Failing closed for session {session_id}: Main App unreachable")
                try:
                    await websocket_client.close()
                except Exception:
                    pass
                return

        if agent_config:
            system_prompt = agent_config.get("system_prompt", STATIC_CONFIG["system_prompt"])
            welcome_message = agent_config.get("welcome_message", STATIC_CONFIG["welcome_message"])
            language = agent_config.get("language", STATIC_CONFIG["language"])
            llm_model = agent_config.get("llm_model", STATIC_CONFIG["llm_config"]["model"])
            tts_provider = agent_config.get("tts_provider", STATIC_CONFIG["tts_config"]["provider"])
            tts_voice = agent_config.get("tts_voice", STATIC_CONFIG["tts_config"]["voice_id"])
            enabled_tools = agent_config.get("enabled_tools")
            rag_collection_id = agent_config.get("rag_collection_id")
        else:
            system_prompt = STATIC_CONFIG["system_prompt"]
            welcome_message = STATIC_CONFIG["welcome_message"]
            language = STATIC_CONFIG["language"]
            llm_model = STATIC_CONFIG["llm_config"]["model"]
            tts_provider = STATIC_CONFIG["tts_config"]["provider"]
            tts_voice = STATIC_CONFIG["tts_config"]["voice_id"]
            enabled_tools = None
            rag_collection_id = None

        # ==================== DYNAMIC AGENT CONFIG ====================
        agent_config = None
        try:
            agent_config = await MainAppClient().get_agent_config(session_id)
        except Exception as e:
            logger.error(f"❌ get_agent_config failed for session {session_id}: {e}")
            if os.getenv("ENVIRONMENT") == "development":
                agent_config = None
            else:
                logger.error("Failing closed: aborting call because Main App config is unavailable")
                try:
                    await websocket_client.close()
                except Exception:
                    pass
                return

        if not agent_config:
            if os.getenv("ENVIRONMENT") == "development":
                logger.warning("⚠️ Falling back to STATIC_CONFIG (development mode)")
                agent_config = STATIC_CONFIG
            else:
                logger.error("Failing closed: no agent config returned by Main App")
                try:
                    await websocket_client.close()
                except Exception:
                    pass
                return

        system_prompt = agent_config.get("system_prompt", STATIC_CONFIG["system_prompt"])
        welcome_message = agent_config.get("welcome_message", STATIC_CONFIG["welcome_message"])
        llm_model = agent_config.get("llm_model", STATIC_CONFIG["llm_config"]["model"])
        tts_provider = agent_config.get("tts_provider", STATIC_CONFIG["tts_config"]["provider"])
        tts_voice = agent_config.get("tts_voice", STATIC_CONFIG["tts_config"]["voice_id"])
        language = agent_config.get("language", STATIC_CONFIG["language"])
        enabled_tools = agent_config.get("enabled_tools", [])
        rag_collection_id = agent_config.get("rag_collection_id")

        logger.info(f"🚀 Starting simplified voice bot - call_id: {call_id}, session: {session_id}, task: {task_id}")
        
        # Initialize latency logger for this call
        latency_logger = CallLatencyLogger(call_id, task_id)
        
        # Import required components
        from pipecat.audio.vad.silero import SileroVADAnalyzer
        from pipecat.audio.vad.vad_analyzer import VADParams
        from llm_handler_simple import SimpleLLMHandler
        
        # Create VAD analyzer with optimized settings for interruptions
        vad_start = time.time()
        vad_analyzer = SileroVADAnalyzer(
            sample_rate=16000,
            params=VADParams(
                confidence=0.7,         # Higher threshold to reduce background noise sensitivity
                start_secs=0.2,         # Require sustained sound before detecting speech
                stop_secs=0.3,          # Shorter pause before considering user stopped
                min_volume=0.6,         # Higher volume threshold to filter out quiet noise
            ),
        )
        vad_ms = (time.time() - vad_start) * 1000
        latency_logger.log("🎤", "VAD_INIT", vad_ms)
        
        twilio_account_sid = os.getenv("TWILIO_ACCOUNT_SID")
        twilio_auth_token = os.getenv("TWILIO_AUTH_TOKEN")
        
        # Create serializer with or without auto_hang_up based on credentials
        serializer_start = time.time()
        if twilio_account_sid and twilio_auth_token:
            serializer = TwilioFrameSerializer(
                stream_sid=stream_sid,
                call_sid=call_id,
                account_sid=twilio_account_sid,
                auth_token=twilio_auth_token
            )
        else:
            # Disable auto_hang_up if credentials not available
            serializer = TwilioFrameSerializer(
                stream_sid=stream_sid
            )
        serializer_ms = (time.time() - serializer_start) * 1000
        latency_logger.log("📦", "SERIALIZER_INIT", serializer_ms)
        
        # Create noise reduction filter to reduce background noise
        noise_filter_start = time.time()
        noise_filter = NoisereduceFilter()
        noise_filter_ms = (time.time() - noise_filter_start) * 1000
        latency_logger.log("🔇", "NOISE_FILTER_INIT", noise_filter_ms)
        logger.info(f"🔇 Noise reduction filter enabled for call {call_id}")
        
        # Create transport
        transport_start = time.time()
        transport = FastAPIWebsocketTransport(
            websocket=websocket_client,
            params=FastAPIWebsocketParams(
                audio_out_enabled=True,
                audio_in_enabled=True,
                add_wav_header=False,
                vad_analyzer=vad_analyzer,
                audio_in_filter=noise_filter,  # Apply noise reduction to incoming audio
                audio_in_passthrough=True,
                serializer=serializer,
            ),
        )
        transport_ms = (time.time() - transport_start) * 1000
        latency_logger.log("🔌", "TRANSPORT_INIT", transport_ms)
        
        # Create services with aiohttp session
        # Each call has its own isolated session - no sharing between calls
        import aiohttp
        session_start = time.time()
        async_session = aiohttp.ClientSession()
        session_ms = (time.time() - session_start) * 1000
        latency_logger.log("🌐", "AIOHTTP_SESSION", session_ms)
        logger.info(f"🔒 Created isolated aiohttp session for call {call_id}, task: {task_id}")
        
        # Create STT service
        stt_start = time.time()
        stt = create_simple_stt(async_session)
        stt_ms = (time.time() - stt_start) * 1000
        latency_logger.log("🗣️", "STT_SERVICE", stt_ms)
        
        # Create TTS service
        tts_start = time.time()
        tts = create_simple_tts(async_session)
        tts_ms = (time.time() - tts_start) * 1000
        latency_logger.log("🔊", "TTS_SERVICE", tts_ms)
        
        # Create LLM client
        llm_start = time.time()
        groq_client = create_simple_llm()
        llm_ms = (time.time() - llm_start) * 1000
        latency_logger.log("🧠", "LLM_CLIENT", llm_ms)
        
        # Create LLM handler - pure LLM responses only
        # Each call has its own handler instance with isolated conversation history
        handler_start = time.time()
        llm_handler = SimpleLLMHandler(
            system_message=STATIC_CONFIG["system_prompt"],
            language=STATIC_CONFIG["language"],
            initial_message={"role": "assistant", "content": STATIC_CONFIG["welcome_message"]},
            call_id=call_id,
            user_id=tenant_id,
            session_id=session_id,
            agent_name=STATIC_CONFIG["agent_name"],
            agent_type=STATIC_CONFIG["agent_type"],
            llm_engine_model=STATIC_CONFIG["llm_config"]["model"],
            groq_client=groq_client,
            task_id=task_id
        )
        handler_ms = (time.time() - handler_start) * 1000
        latency_logger.log("👤", "HANDLER_INIT", handler_ms)
        logger.info(f"🔒 Created isolated LLM handler for call {call_id}, task: {task_id}")
        
        # Create pipeline
        pipeline_start = time.time()
        pipeline = Pipeline([
            transport.input(),
            stt,
            llm_handler,
            tts,
            transport.output(),
        ])
        pipeline_ms = (time.time() - pipeline_start) * 1000
        latency_logger.log("⚙️", "PIPELINE_CREATE", pipeline_ms)
        
        # Create task
        task_start = time.time()
        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                allow_interruptions=True,
                enable_metrics=True,
                enable_usage_metrics=True,
            ),
        )
        task_ms = (time.time() - task_start) * 1000
        latency_logger.log("📋", "TASK_CREATE", task_ms)
        
        # Create runner
        runner = PipelineRunner()
        
        # Setup transport event handlers
        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            logger.info(f"✅ Client connected - call_id: {call_id}")
            # Send welcome message as TextFrame (not dict)
            await task.queue_frame(TextFrame(text=STATIC_CONFIG["welcome_message"]))
        
        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info(f"👋 Client disconnected - call_id: {call_id}")
            await task.cancel()
        
        logger.info(f"✅ Bot pipeline ready - call_id: {call_id}")
        return task, runner
        
    except Exception as e:
        logger.error(f"❌ Error in run_bot_call_voice: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None
