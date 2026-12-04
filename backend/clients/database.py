"""
backend/clients/database.py
===========================
Supabase REST API client using httpx directly.
No supabase package needed - avoids dependency hell.
"""

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

from config import settings


class DatabaseError(Exception):
    def __init__(self, message: str, operation: str):
        self.message = message
        self.operation = operation
        super().__init__(f"{operation}: {message}")


class DatabaseClient:
    """Supabase REST API client with RLS enforcement."""
    
    def __init__(self, user_jwt: Optional[str] = None, user_id: Optional[str] = None):
        self.user_id = user_id
        self.user_jwt = user_jwt
        self.base_url = f"{settings.supabase_url}/rest/v1"
        self.headers = {
            "apikey": settings.supabase_anon_key,
            "Content-Type": "application/json",
            "Prefer": "return=representation"
        }
        if user_jwt:
            self.headers["Authorization"] = f"Bearer {user_jwt}"
    
    async def _request(self, method: str, table: str, params: Dict = None, data: Dict = None) -> Any:
        """Make request to Supabase REST API."""
        url = f"{self.base_url}/{table}"
        async with httpx.AsyncClient() as client:
            response = await client.request(
                method=method,
                url=url,
                headers=self.headers,
                params=params,
                json=data
            )
            if response.status_code >= 400:
                raise DatabaseError(f"HTTP {response.status_code}: {response.text}", table)
            if response.text:
                return response.json()
            return None
    
    async def _select(self, table: str, columns: str = "*", filters: Dict = None, order: str = None, limit: int = None, desc: bool = False) -> List[Dict]:
        """SELECT query."""
        params = {"select": columns}
        if filters:
            for key, value in filters.items():
                params[key] = f"eq.{value}"
        if order:
            params["order"] = f"{order}.{'desc' if desc else 'asc'}"
        if limit:
            params["limit"] = str(limit)
        return await self._request("GET", table, params=params) or []
    
    async def _insert(self, table: str, data: Dict) -> Dict:
        """INSERT query."""
        result = await self._request("POST", table, data=data)
        return result[0] if result else data
    
    async def _update(self, table: str, data: Dict, filters: Dict) -> Dict:
        """UPDATE query."""
        params = {}
        for key, value in filters.items():
            params[key] = f"eq.{value}"
        result = await self._request("PATCH", table, params=params, data=data)
        return result[0] if result else {}
    
    async def _delete(self, table: str, filters: Dict) -> bool:
        """DELETE query."""
        params = {}
        for key, value in filters.items():
            params[key] = f"eq.{value}"
        await self._request("DELETE", table, params=params)
        return True
    
    # === USER ===
    
    async def get_or_create_user(self, user_data: Dict = None) -> Dict:
        user_data = user_data or {}
        result = await self._select("users", filters={"id": self.user_id})
        
        if result:
            await self._update("users", {"last_login_at": datetime.now(timezone.utc).isoformat()}, {"id": self.user_id})
            return result[0]
        
        new_user = {
            "id": self.user_id,
            "display_name": user_data.get("display_name", "User"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "last_login_at": datetime.now(timezone.utc).isoformat()
        }
        await self._insert("users", new_user)
        
        # Create relationship score
        await self._insert("relationship_scores", {
            "user_id": self.user_id,
            "score": 0.0,
            "score_history": []
        })
        
        return new_user
    
    # === SESSIONS ===
    
    async def get_user_sessions(self) -> List[Dict]:
        return await self._select("sessions", filters={"user_id": self.user_id}, order="session_number")
    
    async def get_session(self, session_id: str) -> Optional[Dict]:
        result = await self._select("sessions", filters={"id": session_id, "user_id": self.user_id})
        return result[0] if result else None
    
    async def create_session(self, session_name: str = "New Chat") -> Dict:
        existing = await self.get_user_sessions()
        if len(existing) >= settings.max_sessions_per_user:
            raise DatabaseError(f"Max {settings.max_sessions_per_user} sessions", "create_session")
        
        used = {s["session_number"] for s in existing}
        next_num = next(n for n in range(1, 4) if n not in used)
        
        session = await self._insert("sessions", {
            "user_id": self.user_id,
            "session_number": next_num,
            "session_name": session_name,
            "message_count": 0,
            "is_active": True,
            "is_locked": False
        })
        
        # Create session memory
        await self._insert("session_memory", {
            "session_id": session["id"],
            "user_id": self.user_id,
            "personality_trace": [],
            "important_facts": [],
            "recent_emotions": [],
            "eliana_mood_value": 0.70
        })
        
        return session
    
    async def update_session(self, session_id: str, updates: Dict) -> Dict:
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        return await self._update("sessions", updates, {"id": session_id, "user_id": self.user_id})
    
    async def delete_session(self, session_id: str) -> bool:
        return await self._delete("sessions", {"id": session_id, "user_id": self.user_id})
    
    # === MESSAGES ===
    
    async def get_session_messages(self, session_id: str, limit: int = 50) -> List[Dict]:
        return await self._select("messages", filters={"session_id": session_id, "user_id": self.user_id}, order="created_at", limit=limit)
    
    async def get_recent_messages(self, session_id: str, limit: int = 10) -> List[Dict]:
        result = await self._select("messages", columns="role,content,user_emotions,eliana_emotions", filters={"session_id": session_id}, order="created_at", limit=limit, desc=True)
        return list(reversed(result))
    
    async def store_message(self, message: Dict) -> Dict:
        message["user_id"] = self.user_id
        message["created_at"] = datetime.now(timezone.utc).isoformat()
        return await self._insert("messages", message)
    
    # === SESSION MEMORY ===
    
    async def get_session_memory(self, session_id: str) -> Optional[Dict]:
        result = await self._select("session_memory", filters={"session_id": session_id})
        return result[0] if result else None
    
    async def update_session_memory(self, session_id: str, updates: Dict) -> Dict:
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        return await self._update("session_memory", updates, {"session_id": session_id})
    
    # === RELATIONSHIP ===
    
    async def get_relationship_score(self) -> Dict:
        result = await self._select("relationship_scores", filters={"user_id": self.user_id})
        if result:
            return result[0]
        
        default = {"user_id": self.user_id, "score": 0.0, "score_history": []}
        await self._insert("relationship_scores", default)
        return default
    
    async def update_relationship_score(self, new_score: float, delta: float) -> Dict:
        current = await self.get_relationship_score()
        history = current.get("score_history", []) or []
        history.append({
            "delta": delta,
            "new_score": new_score,
            "timestamp": datetime.now(timezone.utc).isoformat()
        })
        
        await self._update("relationship_scores", {
            "score": new_score,
            "score_history": history[-50:],
            "last_updated": datetime.now(timezone.utc).isoformat()
        }, {"user_id": self.user_id})
        
        return {"score": new_score}
    
    # === PERSONALITY ===
    
    async def get_personality_fragments(self, limit: int = 10) -> List[Dict]:
        return await self._select("personality_fragments", filters={"user_id": self.user_id}, order="created_at", limit=limit, desc=True)
    
    async def store_personality_fragment(self, fragment: Dict) -> Dict:
        fragment["user_id"] = self.user_id
        return await self._insert("personality_fragments", fragment)
    
    async def get_soul_sketches(self, limit: int = 5) -> List[Dict]:
        return await self._select("soul_sketches", filters={"user_id": self.user_id}, order="created_at", limit=limit, desc=True)
    
    async def get_soul_picture(self) -> Optional[Dict]:
        result = await self._select("soul_pictures", filters={"user_id": self.user_id})
        return result[0] if result else None


def get_db_client(user_jwt: str, user_id: str) -> DatabaseClient:
    """Get database client for a user."""
    return DatabaseClient(user_jwt=user_jwt, user_id=user_id)
