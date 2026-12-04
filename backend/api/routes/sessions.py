"""
backend/api/routes/sessions.py
==============================
Session management endpoints.
"""

from datetime import datetime
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Request

from api.middleware.auth import get_current_user, AuthenticatedUser
from api.schemas.models import Session, SessionCreate, SessionList
from clients.database import get_db_client, DatabaseError
from config import settings

router = APIRouter(prefix="/sessions", tags=["Sessions"])


def _format_session(session: dict) -> dict:
    """Format session for API response."""
    messages_remaining = settings.max_messages_per_session - session.get("message_count", 0)
    return {
        **session,
        "messages_remaining": max(0, messages_remaining),
        "can_send_message": not session.get("is_locked", False) and messages_remaining > 0
    }


@router.get("", response_model=SessionList)
async def list_sessions(user: AuthenticatedUser = Depends(get_current_user)):
    """Get all sessions for the current user."""
    db = get_db_client(user.jwt, user.id)
    
    sessions = await db.get_user_sessions()
    formatted = [_format_session(s) for s in sessions]
    
    return {
        "sessions": formatted,
        "total": len(sessions),
        "max_sessions": settings.max_sessions_per_user,
        "can_create_more": len(sessions) < settings.max_sessions_per_user
    }


@router.post("", response_model=Session)
async def create_session(
    body: SessionCreate,
    user: AuthenticatedUser = Depends(get_current_user)
):
    """Create a new session."""
    db = get_db_client(user.jwt, user.id)
    
    # Ensure user exists
    await db.get_or_create_user()
    
    try:
        session = await db.create_session(body.session_name)
        return _format_session(session)
    except DatabaseError as e:
        raise HTTPException(status_code=400, detail=str(e.message))


@router.get("/{session_id}", response_model=Session)
async def get_session(
    session_id: str,
    user: AuthenticatedUser = Depends(get_current_user)
):
    """Get a specific session."""
    db = get_db_client(user.jwt, user.id)
    
    session = await db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return _format_session(session)


@router.delete("/{session_id}")
async def delete_session(
    session_id: str,
    user: AuthenticatedUser = Depends(get_current_user)
):
    """Delete a session."""
    db = get_db_client(user.jwt, user.id)
    
    session = await db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    await db.delete_session(session_id)
    return {"success": True, "message": "Session deleted"}


@router.patch("/{session_id}")
async def update_session(
    session_id: str,
    body: SessionCreate,
    user: AuthenticatedUser = Depends(get_current_user)
):
    """Update session name."""
    db = get_db_client(user.jwt, user.id)
    
    session = await db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    updated = await db.update_session(session_id, {"session_name": body.session_name})
    return _format_session(updated)
