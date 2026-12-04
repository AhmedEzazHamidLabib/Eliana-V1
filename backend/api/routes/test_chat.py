"""
backend/api/routes/test_chat.py
===============================
Development-only test endpoint - bypasses auth for testing.
REMOVE THIS FILE BEFORE PRODUCTION!
"""

import sys
from pathlib import Path

# Add eliana_soul to path
BACKEND_DIR = Path(__file__).parent.parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / "eliana_soul"))

from fastapi import APIRouter, Request
from pydantic import BaseModel
from typing import Optional

from core.orchestrator import create_orchestrator
from eliana_soul.session_memory import SessionMemory
from eliana_soul.Eliana_brain import soul_protocol

router = APIRouter(prefix="/test", tags=["Test (Dev Only)"])

# In-memory session for testing
_test_session_memory: Optional[SessionMemory] = None


class TestChatRequest(BaseModel):
    message: str


class TestChatResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    
    response: str
    user_emotions: list
    eliana_emotions: list
    eliana_mood: dict
    processing_time_ms: int
    model_used: str


def get_test_session() -> SessionMemory:
    """Get or create test session memory."""
    global _test_session_memory
    if _test_session_memory is None:
        _test_session_memory = SessionMemory(system_prompt=soul_protocol)
    return _test_session_memory


@router.post("/chat", response_model=TestChatResponse)
async def test_chat(request: Request, body: TestChatRequest):
    """
    Test chat endpoint - NO AUTH REQUIRED.
    Use this to test if Eliana is working.
    
    ⚠️ FOR DEVELOPMENT ONLY - REMOVE BEFORE PRODUCTION!
    """
    
    # Get static data from app
    static_data = request.app.state.static_data
    
    # Get or create session memory
    session_memory = get_test_session()
    
    # Create orchestrator
    orchestrator = create_orchestrator(static_data)
    
    # Process message (run in thread pool since it has sync calls)
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    
    loop = asyncio.get_event_loop()
    with ThreadPoolExecutor() as pool:
        result = await loop.run_in_executor(
            pool,
            lambda: orchestrator.process_message(
                user_input=body.message,
                session_id="test-session",
                user_id="test-user",
                session_memory=session_memory,
                mood_value=0.70,
                relationship_score=0.0
            )
        )
    
    return TestChatResponse(
        response=result.response,
        user_emotions=result.user_emotions,
        eliana_emotions=result.eliana_emotions,
        eliana_mood=result.eliana_mood,
        processing_time_ms=result.processing_time_ms,
        model_used=result.model_used
    )


@router.post("/reset")
async def reset_test_session():
    """Reset the test session memory."""
    global _test_session_memory
    _test_session_memory = None
    return {"success": True, "message": "Test session reset"}


@router.get("/status")
async def test_status():
    """Check test endpoint status."""
    session = get_test_session()
    return {
        "status": "ready",
        "session_messages": len(session.full_chat),
        "warning": "⚠️ This is a development-only endpoint. Remove before production!"
    }