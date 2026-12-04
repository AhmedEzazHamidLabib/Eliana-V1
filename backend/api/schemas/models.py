"""
backend/api/schemas/models.py
=============================
Pydantic schemas for API requests and responses.
"""

from datetime import datetime
from typing import Any, Dict, Generic, List, Optional, TypeVar
from pydantic import BaseModel, Field, ConfigDict, field_validator

T = TypeVar("T")


# ============================================
# BASE
# ============================================

class BaseSchema(BaseModel):
    model_config = ConfigDict(
        from_attributes=True, 
        str_strip_whitespace=True,
        protected_namespaces=()  # Allow fields starting with "model_"
    )


class APIResponse(BaseSchema, Generic[T]):
    success: bool = True
    data: T
    meta: Optional[Dict[str, Any]] = None


class ErrorResponse(BaseSchema):
    success: bool = False
    error: str
    message: str
    request_id: Optional[str] = None


# ============================================
# COMMON
# ============================================

class EmotionScore(BaseSchema):
    emotion: str
    score: float = Field(ge=0, le=1)
    percent: Optional[float] = None


class MoodState(BaseSchema):
    value: float = Field(ge=0, le=1)
    phrase: str


# ============================================
# CHAT
# ============================================

class ChatRequest(BaseSchema):
    session_id: str
    message: str = Field(min_length=1, max_length=10000)
    
    @field_validator("message")
    @classmethod
    def clean(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Message cannot be empty")
        return v


class ChatResponse(BaseSchema):
    response: str
    user_emotions: List[EmotionScore] = Field(default_factory=list)
    eliana_emotions: List[EmotionScore] = Field(default_factory=list)
    eliana_internal_effects: List[str] = Field(default_factory=list)
    eliana_mood: Dict[str, Any]
    relationship_score: float
    messages_remaining: int
    session_locked: bool = False
    processing_time_ms: int
    model_used: str
    used_fallback: bool = False


class Message(BaseSchema):
    id: str
    session_id: str
    role: str
    content: str
    created_at: datetime
    user_emotions: List[EmotionScore] = Field(default_factory=list)


# ============================================
# SESSIONS
# ============================================

class SessionCreate(BaseSchema):
    session_name: str = Field(default="New Chat", max_length=100)


class SessionUpdate(BaseSchema):
    session_name: Optional[str] = Field(None, max_length=100)


class Session(BaseSchema):
    id: str
    user_id: str
    session_number: int
    session_name: str
    message_count: int
    is_active: bool
    is_locked: bool
    created_at: datetime
    updated_at: Optional[datetime] = None
    messages_remaining: int
    can_send_message: bool


class SessionList(BaseSchema):
    sessions: List[Session]
    total: int
    max_sessions: int
    can_create_more: bool


class SessionEndResponse(BaseSchema):
    session_id: str
    ended_at: datetime
    fragment_generated: bool
    fragment_id: Optional[str] = None


# ============================================
# PERSONALITY
# ============================================

class PersonalityFragment(BaseSchema):
    id: str
    fragment_number: int
    personality_snapshot: str
    session_summary: str
    created_at: datetime


class SoulSketch(BaseSchema):
    id: str
    sketch_number: int
    soul_sketch: str
    user_story_summary: str
    created_at: datetime


class SoulPicture(BaseSchema):
    id: str
    soul_picture: str
    user_story_summary: str
    version: int
    created_at: datetime


class PersonalityContext(BaseSchema):
    level: str  # "none", "fragments", "sketch", "picture"
    soul_picture: Optional[SoulPicture] = None
    latest_sketch: Optional[SoulSketch] = None
    recent_fragments: List[PersonalityFragment] = Field(default_factory=list)
    total_fragments: int = 0
    total_sketches: int = 0