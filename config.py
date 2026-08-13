"""
Configuration management for Voice Service
"""

import os
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Voice Service configuration settings"""
    
    # Main App Connection
    MAIN_APP_URL: str = "http://localhost:8000"
    MAIN_APP_API_KEY: Optional[str] = None
    
    # Service Configuration
    NGROK_URL: Optional[str] = None
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    ENVIRONMENT: str = "development"
    
    # LLM Configuration
    GROQ_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    
    # TTS/STT Providers
    DEEPGRAM_API_KEY: Optional[str] = None
    ELEVENLABS_API_KEY: Optional[str] = None
    CARTESIA_API_KEY: Optional[str] = None
    
    # Twilio Configuration
    TWILIO_ACCOUNT_SID: Optional[str] = None
    TWILIO_AUTH_TOKEN: Optional[str] = None
    
    # Authentication
    authjwt_secret_key: Optional[str] = None
    ALGORITHM: str = "HS256"
    
    # Conversation Buffer Settings
    MAX_BUFFER_SIZE: int = 10
    FLUSH_INTERVAL_SECONDS: int = 30
    
    # Call Settings
    MAX_CONCURRENT_CALLS: int = 5
    MAX_CALL_DURATION_MINUTES: int = 45
    

    AGENT_SYSTEM_PROMPT: str = "Hello, how can I help you today?"
    AGENT_WELCOME_MESSAGE: str = "Welcome to our voice service."
    AGENT_NAME: str = "Voice Service"
    TTS_VOICE_ID: str = "default"
    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()
