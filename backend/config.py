"""
backend/config.py
=================
Configuration management. Reads JSON data from ../eliana_soul/
"""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator

# Paths
BACKEND_DIR = Path(__file__).parent
PROJECT_ROOT = BACKEND_DIR.parent
DATA_DIR = PROJECT_ROOT / "eliana_soul"  # JSON files are here


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # AI Keys
    grok_api_key: str = Field(..., description="xAI Grok API key")
    openai_api_key: str = Field(..., description="OpenAI API key")
    
    # Supabase
    supabase_url: str = Field(..., description="Supabase project URL")
    supabase_anon_key: str = Field(..., description="Supabase anonymous key")
    supabase_service_role_key: Optional[str] = Field(None)
    supabase_jwt_secret: str = Field(..., description="JWT secret")
    
    # Server
    port: int = Field(8000)
    debug: bool = Field(False)
    environment: str = Field("development")
    
    # CORS
    allowed_origins: str = Field("http://localhost:3000")
    
    # Limits
    rate_limit_per_minute: int = Field(10)
    rate_limit_per_hour: int = Field(100)
    max_sessions_per_user: int = Field(3)
    max_messages_per_session: int = Field(25)
    message_retention_days: int = Field(15)
    
    # Region
    fly_region: str = Field("syd")
    
    @property
    def allowed_origins_list(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]
    
    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"
    
    @property
    def data_dir(self) -> Path:
        return DATA_DIR
    
    @property
    def grok_base_url(self) -> str:
        return "https://api.x.ai/v1"
    
    @property
    def grok_model(self) -> str:
        return "grok-4-1-fast-reasoning"
    
    @property
    def openai_embedding_model(self) -> str:
        return "text-embedding-3-small"
    
    @property
    def openai_chat_model(self) -> str:
        return "gpt-4o"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()


def validate_settings() -> None:
    """Validate settings at startup."""
    s = get_settings()
    
    if not DATA_DIR.exists():
        raise ValueError(f"Data directory not found: {DATA_DIR}")
    
    required_files = ["emotion_map.json", "eliana_emotion_embeddings.json"]
    for f in required_files:
        if not (DATA_DIR / f).exists():
            raise ValueError(f"Required file not found: {DATA_DIR / f}")
    
    print(f"✅ Config loaded | Env: {s.environment} | Data: {DATA_DIR}")
