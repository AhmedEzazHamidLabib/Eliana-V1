"""
backend/api/routes/chat.py
==========================
Chat endpoint - main interaction with Eliana.
"""

import sys
from pathlib import Path

# Add eliana_soul to path
BACKEND_DIR = Path(__file__).parent.parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import APIRouter, Depends, HTTPException, Request

from api.middleware.auth import get_current_user, AuthenticatedUser
from api.schemas.models import ChatRequest, ChatResponse
from clients.database import get_db_client, DatabaseError
from core.orchestrator import create_orchestrator
from config import settings

# Import SessionMemory from eliana_soul
from eliana_soul.session_memory import SessionMemory
from eliana_soul.Eliana_brain import soul_protocol

router = APIRouter(prefix="/chat", tags=["Chat"])

# Cache session memories per session_id
_session_memories = {}


def get_or_create_session_memory(session_id: str) -> SessionMemory:
    """Get existing session memory or create new one."""
    if session_id not in _session_memories:
        _session_memories[session_id] = SessionMemory(system_prompt=soul_protocol)
    return _session_memories[session_id]


@router.post("", response_model=ChatResponse)
async def send_message(
    request: Request,
    body: ChatRequest,
    user: AuthenticatedUser = Depends(get_current_user)
):
    """Send a message to Eliana and get her response."""
    
    db = get_db_client(user.jwt, user.id)
    
    # Get session
    session = await db.get_session(body.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    # Check if session is locked
    if session.get("is_locked"):
        raise HTTPException(
            status_code=400, 
            detail="Session is locked. Please start a new session."
        )
    
    # Check message limit
    if session.get("message_count", 0) >= settings.max_messages_per_session:
        raise HTTPException(
            status_code=400,
            detail=f"Session message limit ({settings.max_messages_per_session}) reached."
        )
    
    # Get or create session memory
    session_memory = get_or_create_session_memory(body.session_id)
    
    # Load conversation history from DB into session memory if empty
    if not session_memory.full_chat:
        history = await db.get_session_messages(body.session_id, limit=20)
        for msg in history:
            if msg.get("role") == "user":
                session_memory.add_user_message(msg.get("content", ""))
            else:
                session_memory.add_assistant_message(msg.get("content", ""))
    
    # Get session memory state for mood
    db_session_memory = await db.get_session_memory(body.session_id)
    mood_value = db_session_memory.get("eliana_mood_value", 0.70) if db_session_memory else 0.70
    
    # Get relationship score
    relationship_data = await db.get_relationship_score()
    relationship_score = relationship_data.get("score", 0.0)
    
    # Get static data from app state
    static_data = request.app.state.static_data
    
    # Create orchestrator and process message (synchronous)
    orchestrator = create_orchestrator(static_data)
    
    # Run synchronous process_message in thread pool
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    
    loop = asyncio.get_event_loop()
    with ThreadPoolExecutor() as pool:
        result = await loop.run_in_executor(
            pool,
            lambda: orchestrator.process_message(
                user_input=body.message,
                session_id=body.session_id,
                user_id=user.id,
                session_memory=session_memory,
                mood_value=mood_value,
                relationship_score=relationship_score
            )
        )
    
    # Store user message in DB
    await db.store_message({
        "session_id": body.session_id,
        "role": "user",
        "content": body.message,
        "user_emotions": result.user_emotions
    })
    
    # Store Eliana's response in DB
    await db.store_message({
        "session_id": body.session_id,
        "role": "eliana",
        "content": result.response,
        "eliana_emotions": result.eliana_emotions,
        "eliana_internal_effects": result.eliana_internal_effects,
        "eliana_mood_value": result.eliana_mood["value"],
        "eliana_mood_phrase": result.eliana_mood["phrase"],
        "processing_time_ms": result.processing_time_ms,
        "model_used": result.model_used
    })
    
    # Update session message count
    new_count = session.get("message_count", 0) + 2  # User + Eliana
    is_locked = new_count >= settings.max_messages_per_session
    await db.update_session(body.session_id, {
        "message_count": new_count,
        "is_locked": is_locked
    })
    
    # Update session memory in DB
    await db.update_session_memory(body.session_id, {
        "eliana_mood_value": result.eliana_mood["value"],
        "eliana_mood_phrase": result.eliana_mood["phrase"],
        "recent_emotions": result.user_emotions[:5]
    })
    
    # Update relationship score in DB
    await db.update_relationship_score(result.relationship_score, 0)
    
    # Calculate messages remaining
    messages_remaining = max(0, settings.max_messages_per_session - new_count)
    
    return ChatResponse(
        response=result.response,
        user_emotions=result.user_emotions,
        eliana_emotions=result.eliana_emotions,
        eliana_internal_effects=result.eliana_internal_effects,
        eliana_mood=result.eliana_mood,
        relationship_score=result.relationship_score,
        messages_remaining=messages_remaining,
        session_locked=is_locked,
        processing_time_ms=result.processing_time_ms,
        model_used=result.model_used,
        used_fallback=result.used_fallback
    )


@router.get("/{session_id}/history")
async def get_chat_history(
    session_id: str,
    limit: int = 50,
    user: AuthenticatedUser = Depends(get_current_user)
):
    """Get chat history for a session."""
    
    db = get_db_client(user.jwt, user.id)
    
    session = await db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    messages = await db.get_session_messages(session_id, limit=limit)
    
    return {
        "session_id": session_id,
        "messages": messages,
        "total_count": len(messages)
    }


@router.delete("/{session_id}/memory")
async def clear_session_memory(
    session_id: str,
    user: AuthenticatedUser = Depends(get_current_user)
):
    """Clear in-memory session state (for debugging)."""
    
    if session_id in _session_memories:
        del _session_memories[session_id]
        return {"success": True, "message": "Session memory cleared"}
    
    return {"success": True, "message": "No session memory found"}
