"""
backend/core/orchestrator.py
============================
Main chat orchestrator - wraps Eliana_brain.py main loop exactly.
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

# Add eliana_soul to path for importing
BACKEND_DIR = Path(__file__).parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import EXACTLY what the main loop uses
from eliana_soul.Eliana_brain import (
    handle_user_input,
    summarize_interaction
)
from eliana_soul.session_memory import SessionMemory
from eliana_soul.relationship_tracker import RelationshipTracker
from eliana_soul.eliana_mood import update_eliana_emotional_state, ELIANA_BASELINE
from eliana_soul.utils import log


@dataclass
class ChatResult:
    """Result of processing a chat message."""
    response: str
    eliana_mood: Dict
    relationship_score: float
    processing_time_ms: int
    interaction_summary: Dict
    # Add back fields needed by routes
    user_emotions: list
    eliana_emotions: list
    eliana_internal_effects: list
    model_used: str = "grok-4-1-fast-reasoning"
    used_fallback: bool = False

class Orchestrator:
    """Wraps Eliana_brain.py main loop exactly."""

    def __init__(self, static_data: Dict[str, Any]):
        """
        Initialize orchestrator with static data loaded at startup.

        Args:
            static_data: Preloaded static data from main.py (app.state.static_data)
        """
        # Store reference to static data (no copying, no transformation)
        self.static_data = static_data

        # Relationship tracker
        self.relationship_tracker = RelationshipTracker()

    def process_message(
            self,
            user_input: str,
            session_id: str,
            user_id: str,
            session_memory: SessionMemory,
            mood_value: float = ELIANA_BASELINE,
            relationship_score: float = 0.0
    ) -> ChatResult:
        """
        Process a user message and generate Eliana's response.
        EXACT replication of the main loop from Eliana_brain.py
        """
        start_time = time.perf_counter()

        log("Processing", f"User input: {user_input[:100]}...")

        # === EXACT MAIN LOOP FROM ELIANA_BRAIN.PY ===

        # 1. Call handle_user_input (does all the brain processing)
        reply, full_prompt_data = handle_user_input(
            user_input=user_input,
            user_id=user_id,
            session_memory=session_memory,
            tracker=self.relationship_tracker,
            static_data=self.static_data
        )

        print(f"Eliana: {reply}\n")

        # 2. Update session memory
        session_memory.last_user_message = user_input
        session_memory.update_recent_history()

        # 3. Generate and store complete interaction record
        summary_record = summarize_interaction(
            user_input=user_input,
            eliana_response=reply,
            full_prompt_data=full_prompt_data
        )

        # 4. Update Eliana's mood dynamically
        detected_eliana_emotion = summary_record["meta"]["eliana_emotion"]
        current_mood_value, _ = session_memory.eliana_mood_state
        new_mood_value, mood_phrase = update_eliana_emotional_state(
            current_mood_value,
            detected_eliana_emotion
        )
        session_memory.eliana_mood_state = (new_mood_value, mood_phrase)

        print(f"[💫] Eliana Emotional Value: {new_mood_value:.3f}")
        print(f"[🫀] Internal Mood: {mood_phrase}")

        # 5. Store in memory
        session_memory.session_summary.append(summary_record)

        # === END OF MAIN LOOP ===

        # Calculate processing time
        processing_time_ms = int((time.perf_counter() - start_time) * 1000)
        log("Processing complete", f"{processing_time_ms}ms")

        return ChatResult(
            response=reply,
            eliana_mood={"value": new_mood_value, "phrase": mood_phrase},
            relationship_score=full_prompt_data.get("rel_score", 0.0),
            processing_time_ms=processing_time_ms,
            interaction_summary=summary_record,
            # Extract from summary_record for route compatibility
            user_emotions=summary_record["meta"].get("user_emotions", []),
            eliana_emotions=[{"emotion": summary_record["meta"].get("eliana_emotion", ""), "score": 0.8}],
            eliana_internal_effects=[],  # Can extract from full_prompt_data if needed
            model_used="grok-4-1-fast-reasoning",
            used_fallback=False
        )

def create_orchestrator(static_data: Dict[str, Any]) -> Orchestrator:
    """Factory function to create an orchestrator."""
    return Orchestrator(static_data)