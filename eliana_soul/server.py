"""
===========================================================================
    Eliana API Server (Heavy Mode - Multi-User Sessions)
    -----------------------------------------------------
    This FastAPI server manages separate SessionMemory instances for each
    user, ensuring conversations don't mix between users.

    Session Management:
    - Each user_id gets their own isolated SessionMemory
    - Sessions persist in memory during server runtime
    - Optional session cleanup after inactivity
    - Same exact reasoning pipeline per user as CLI

    Endpoints:
        GET  /                  — health banner with timestamp
        POST /api/chat          — main conversational endpoint
        GET  /health            — quick status check
        POST /api/clear-session — clear a user's session
        GET  /api/sessions      — list active sessions (debug)
===========================================================================
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any, Optional
from datetime import datetime, timezone, timedelta
import traceback
import json
import threading
import time

# === Import Core System ===
from Eliana_brain import (
    handle_user_input,
    summarize_interaction,
    load_static_data,
    soul_protocol,
)
from session_memory import SessionMemory
from relationship_tracker import RelationshipTracker
from eliana_mood import update_eliana_emotional_state, ELIANA_BASELINE

# ——————————————————————————————————————————————
#          MULTI-USER SESSION MANAGEMENT
# ——————————————————————————————————————————————

app = FastAPI(
    title="Eliana API (Multi-User)",
    description="Heavy-mode conversational reasoning with per-user sessions.",
    version="2.1"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Load static data globally (shared across all users) ===
print("[🔧] Loading static data...")
STATIC_DATA = load_static_data()
print("[✅] Static data loaded successfully")

# === Relationship Tracker (global, tracks all users) ===
TRACKER = RelationshipTracker("relationships.json")


# === USER SESSION MANAGEMENT ===
class UserSession:
    """Wrapper for per-user session data"""

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.session = SessionMemory(system_prompt=soul_protocol)
        self.eliana_emotional_value = ELIANA_BASELINE
        self.last_activity = datetime.now(timezone.utc)
        self.created_at = datetime.now(timezone.utc)

    def update_activity(self):
        self.last_activity = datetime.now(timezone.utc)

    def get_inactivity_minutes(self) -> float:
        delta = datetime.now(timezone.utc) - self.last_activity
        return delta.total_seconds() / 60


# === Session Storage (in-memory dictionary) ===
user_sessions: Dict[str, UserSession] = {}
sessions_lock = threading.Lock()

# === Configuration ===
SESSION_TIMEOUT_MINUTES = 60  # Clear sessions after 60 minutes of inactivity
CLEANUP_INTERVAL_SECONDS = 300  # Run cleanup every 5 minutes


def get_or_create_session(user_id: str) -> UserSession:
    """
    Get existing session for user or create a new one.
    Thread-safe with locking.
    """
    with sessions_lock:
        if user_id not in user_sessions:
            print(f"[🆕] Creating new session for user: {user_id}")
            user_sessions[user_id] = UserSession(user_id)
        else:
            print(f"[🔄] Retrieving existing session for user: {user_id}")

        # Update last activity timestamp
        user_sessions[user_id].update_activity()
        return user_sessions[user_id]


def cleanup_inactive_sessions():
    """
    Background task to clean up sessions after inactivity.
    Runs periodically to prevent memory buildup.
    """
    while True:
        time.sleep(CLEANUP_INTERVAL_SECONDS)

        with sessions_lock:
            inactive_users = [
                user_id for user_id, user_session in user_sessions.items()
                if user_session.get_inactivity_minutes() > SESSION_TIMEOUT_MINUTES
            ]

            for user_id in inactive_users:
                print(f"[🗑️] Cleaning up inactive session for: {user_id}")
                del user_sessions[user_id]

            if inactive_users:
                print(f"[✅] Cleaned up {len(inactive_users)} inactive sessions")


# === Start background cleanup thread ===
cleanup_thread = threading.Thread(target=cleanup_inactive_sessions, daemon=True)
cleanup_thread.start()


# === API Request Schemas ===
class ChatRequest(BaseModel):
    user_id: str
    message: str


class ClearSessionRequest(BaseModel):
    user_id: str


# === ENDPOINTS ===

@app.get("/")
def home():
    with sessions_lock:
        active_count = len(user_sessions)

    return {
        "message": "Eliana API active (multi-user sessions).",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "active_sessions": active_count,
        "registered_users": len(TRACKER.data)
    }


@app.post("/api/chat")
async def chat(req: ChatRequest) -> Dict[str, Any]:
    """
    Main conversational endpoint - isolated per user.

    Flow (identical to CLI, but per-user session):
    1. Get or create user's session
    2. Validate/register user in tracker
    3. Call handle_user_input() with user's session
    4. Update user's session memory
    5. Generate summary for user's session
    6. Update user's mood state
    7. Persist to JSONL
    8. Return reply with debug info
    """
    try:
        user_id = req.user_id.strip()
        user_message = req.message.strip()
        timestamp = datetime.now(timezone.utc).isoformat()

        # === GET USER-SPECIFIC SESSION ===
        user_session = get_or_create_session(user_id)

        # === Ensure user exists in relationship tracker ===
        existing = TRACKER.get_user_relationship(user_id)
        if not existing:
            TRACKER.register_user(user_id, user_id)
            print(f"[👤] New user registered: {user_id}")

        relationship_score = TRACKER.get_score(user_id)

        # === STEP 1: HEAVY MODE PIPELINE (with user's session) ===
        reply, full_prompt_data = handle_user_input(
            user_input=user_message,
            user_id=user_id,
            session_memory=user_session.session,  # User-specific session
            tracker=TRACKER,
            static_data=STATIC_DATA
        )

        # === STEP 2: UPDATE USER'S SESSION MEMORY ===
        user_session.session.last_user_message = user_message
        user_session.session.update_recent_history()

        # === STEP 3: GENERATE SUMMARY FOR USER ===
        summary_record = summarize_interaction(
            user_input=user_message,
            eliana_response=reply,
            full_prompt_data=full_prompt_data
        )

        # === STEP 4: UPDATE USER'S MOOD STATE ===
        detected_eliana_emotion = summary_record["meta"]["eliana_emotion"]
        user_session.eliana_emotional_value, mood_phrase = update_eliana_emotional_state(
            user_session.eliana_emotional_value,  # User-specific mood
            detected_eliana_emotion
        )

        # === STEP 5: STORE MOOD IN USER'S SESSION ===
        user_session.session.eliana_mood_state = (
            user_session.eliana_emotional_value,
            mood_phrase
        )

        # === STEP 6: APPEND TO USER'S SESSION SUMMARY ===
        user_session.session.session_summary.append(summary_record)

        # === STEP 7: PERSIST TO JSONL (with user_id tag) ===
        log_entry = {
            "user_id": user_id,
            "timestamp": timestamp,
            **summary_record
        }

        with open("eliana_memory_log.jsonl", "a", encoding="utf-8") as f:
            json.dump(log_entry, f, ensure_ascii=False)
            f.write("\n")

        # === STEP 8: CONSOLE DEBUG ===
        print(f"[💬] {user_id}: {user_message[:50]}...")
        print(f"[💫] Eliana Emotional Value: {user_session.eliana_emotional_value:.3f}")
        print(f"[🫀] Internal Mood: {mood_phrase}")
        print(f"[💾] Interaction logged")

        # === API RESPONSE ===
        debug_info = {
            "user_id": user_id,
            "timestamp": timestamp,
            "session_age_minutes": round(user_session.get_inactivity_minutes(), 2),
            "message_count": len(user_session.session.conversation_history),
            "relationship_score": relationship_score,
            "eliana_mood_value": round(user_session.eliana_emotional_value, 3),
            "eliana_mood_phrase": mood_phrase,
            "detected_eliana_emotion": detected_eliana_emotion,
            "user_emotions": list(
                full_prompt_data.get("emotion_state", {})
                .get("emotional_shift", {})
                .keys()
            )[:3],
            "core_value_resonances": [
                {
                    "principle": v.get("principle", ""),
                    "score": round(v.get("score", 0), 3)
                } for v in user_session.session.core_value_resonance[-3:]
            ],
            "core_fragment_resonances": [
                {
                    "summary": f.get("summary", ""),
                    "score": round(f.get("score", 0), 3)
                } for f in user_session.session.core_fragment_resonance[-3:]
            ],
        }

        return {
            "reply": reply,
            "debug": debug_info
        }

    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"[❌] Error in /api/chat: {str(e)}")
        print(error_trace)
        return {
            "error": str(e),
            "traceback": error_trace
        }


@app.post("/api/clear-session")
async def clear_session(req: ClearSessionRequest):
    """Clear a user's session (useful for testing or user request)"""
    user_id = req.user_id.strip()

    with sessions_lock:
        if user_id in user_sessions:
            del user_sessions[user_id]
            print(f"[🗑️] Cleared session for: {user_id}")
            return {"message": f"Session cleared for {user_id}"}
        else:
            raise HTTPException(status_code=404, detail=f"No active session for {user_id}")


@app.get("/api/sessions")
def list_sessions():
    """Debug endpoint: list all active sessions"""
    with sessions_lock:
        session_info = [
            {
                "user_id": user_id,
                "created_at": user_session.created_at.isoformat(),
                "last_activity": user_session.last_activity.isoformat(),
                "inactivity_minutes": round(user_session.get_inactivity_minutes(), 2),
                "message_count": len(user_session.session.conversation_history),
                "mood_value": round(user_session.eliana_emotional_value, 3)
            }
            for user_id, user_session in user_sessions.items()
        ]

    return {
        "active_sessions": len(session_info),
        "sessions": session_info
    }


@app.get("/health")
def health_check():
    """Quick health status endpoint"""
    with sessions_lock:
        active_sessions = len(user_sessions)

    return {
        "status": "ok",
        "active_sessions": active_sessions,
        "registered_users": len(TRACKER.data),
        "session_timeout_minutes": SESSION_TIMEOUT_MINUTES
    }


# === LOCAL SERVER RUNNER ===
if __name__ == "__main__":
    import uvicorn

    print("[🚀] Starting Eliana API server (Multi-User)...")
    print(f"[⏰] Session timeout: {SESSION_TIMEOUT_MINUTES} minutes")
    print(f"[🧹] Cleanup interval: {CLEANUP_INTERVAL_SECONDS} seconds")
    print("[🔗] Server will be available at: http://127.0.0.1:8000")
    print("[📚] API docs will be available at: http://127.0.0.1:8000/docs")
    uvicorn.run(
        "server:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )