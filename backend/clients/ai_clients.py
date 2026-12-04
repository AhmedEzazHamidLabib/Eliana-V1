"""
backend/clients/ai_clients.py
=============================
Grok client for response generation with circuit breaker and fallback.
Note: OpenAI embeddings are handled by eliana_soul modules directly.
"""

import time
from enum import Enum
from typing import Dict, List, Optional, Tuple

from openai import AsyncOpenAI

from config import settings


# ============================================
# CIRCUIT BREAKER STATE
# ============================================

class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


# ============================================
# GROK CLIENT
# ============================================

class GrokClient:
    """Grok client with circuit breaker and GPT-4o fallback."""
    
    FAILURE_THRESHOLD = 5
    RECOVERY_TIMEOUT = 60.0
    
    def __init__(self):
        self._client = AsyncOpenAI(
            api_key=settings.grok_api_key,
            base_url=settings.grok_base_url
        )
        self._fallback_client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._last_failure: Optional[float] = None
    
    def _check_circuit(self) -> bool:
        if self._state == CircuitState.CLOSED:
            return True
        if self._state == CircuitState.OPEN and self._last_failure:
            if time.time() - self._last_failure >= self.RECOVERY_TIMEOUT:
                self._state = CircuitState.HALF_OPEN
                return True
        return self._state == CircuitState.HALF_OPEN
    
    def _record_success(self):
        self._state = CircuitState.CLOSED
        self._failures = 0
    
    def _record_failure(self):
        self._failures += 1
        self._last_failure = time.time()
        if self._failures >= self.FAILURE_THRESHOLD:
            self._state = CircuitState.OPEN
    
    async def generate_response(
        self,
        messages: List[Dict],
        temperature: float = 0.6,
        max_tokens: int = 2000
    ) -> Tuple[str, str, bool]:
        """Generate response. Returns (text, model_used, used_fallback)."""
        
        if not self._check_circuit():
            print("[DEBUG] Grok circuit open, using fallback")
            return await self._fallback(messages, temperature, max_tokens)
        
        try:
            start = time.perf_counter()
            response = await self._client.chat.completions.create(
                model=settings.grok_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            elapsed = int((time.perf_counter() - start) * 1000)
            
            self._record_success()
            print(f"[DEBUG] Grok response: {elapsed}ms")
            return response.choices[0].message.content.strip(), settings.grok_model, False
        
        except Exception as e:
            print(f"[DEBUG] Grok failed: {e}")
            self._record_failure()
            return await self._fallback(messages, temperature, max_tokens)
    
    async def _fallback(self, messages: List[Dict], temperature: float, max_tokens: int) -> Tuple[str, str, bool]:
        """Use GPT-4o as fallback."""
        try:
            response = await self._fallback_client.chat.completions.create(
                model=settings.openai_chat_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            print("[DEBUG] Used GPT-4o fallback")
            return response.choices[0].message.content.strip(), settings.openai_chat_model, True
        except Exception as e:
            raise Exception(f"Both Grok and OpenAI failed: {e}")
    
    def get_circuit_status(self) -> Dict:
        return {"state": self._state.value, "failures": self._failures}


# ============================================
# SINGLETON INSTANCE
# ============================================

_grok_client: Optional[GrokClient] = None


def get_grok_client() -> GrokClient:
    global _grok_client
    if _grok_client is None:
        _grok_client = GrokClient()
    return _grok_client
