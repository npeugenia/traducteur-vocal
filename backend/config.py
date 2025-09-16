from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    PROJECT_NAME: str = "Traducteur Vocal Temps Réel"
    VERSION: str = "0.1.0"
    
    # WebSocket Config
    WS_HOST: str = "0.0.0.0"
    WS_PORT: int = 8000
    WS_MAX_CONNECTIONS: int = 100
    
    # Audio Config
    SAMPLE_RATE: int = 16000
    CHANNELS: int = 1
    CHUNK_DURATION_MS: int = 100
    
    # API Keys (à définir dans .env)
    PERPLEXITY_API_KEY: Optional[str] = None
    ELEVENLABS_API_KEY: Optional[str] = None
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
