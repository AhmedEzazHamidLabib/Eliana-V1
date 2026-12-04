"""
=====================================================================
RelationshipTracker — Persistent User–Eliana Trust Scoring System
=====================================================================

Purpose
-------
This module maintains a persistent trust score for each user interacting
with Eliana. It models relational closeness, long-term familiarity, and
emotional safety, allowing Eliana to modulate her tone and depth
dynamically based on the relationship's maturity.

The score:
    • Starts at 0 for all new users.
    • Gradually increases through consistent emotionally meaningful interaction.
    • Decays slowly with inactivity.
    • Updates through a trust-based multiplier ensuring:
        - Early trust is earned slowly.
        - Mid-level trust grows steadily.
        - High trust becomes increasingly stable and harder to change.

Stored Data Format (relationships.json)
---------------------------------------
{
    "user_id": {
        "name": "User’s name",
        "score": float (0–100),
        "last_updated": timestamp
    },
    ...
}

Core Features
-------------
• Persistent JSON-backed relationship memory.
• Automatic aging/decay when users disappear for several days.
• Trust multiplier scaling (early → cautious, deep → gentle).
• Manual score adjustments.
• Used across:
    - Full prompt construction,
    - Tone modulation,
    - Memory shaping,
    - Emotional interpretation.

This is a foundational part of Eliana’s personality system.
=====================================================================
"""

import json
import time
import openai
import os
from typing import Dict, Optional
from dotenv import load_dotenv

# === Load API Key ===
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

# === Relationship Tracker ===
class RelationshipTracker:
    """
        Tracks and updates long-term relationship trust between a user and Eliana.
        Stores trust score, name, and last-updated time in a persistent JSON file.

        Relationship score meaning:
            0–20   → stranger, cautious warmth
            20–40  → early familiarity
            40–60  → growing emotional safety
            60–80  → stable closeness
            80–90  → deep trust
            90–100 → full emotional openness

        Used by the prompt engine to modulate Eliana’s behavior.
        """
    def __init__(self, path="relationships.json"):
        self.path = path
        self.data = self._load()

    def _load(self) -> Dict:
        try:
            with open(self.path, "r") as f:
                content = f.read().strip()
                if not content:
                    return {}
                return json.loads(content)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def save(self):
        with open(self.path, "w") as f:
            json.dump(self.data, f, indent=2)

    def get_score(self, user_id: str) -> float:
        return self.data.get(user_id, {}).get("score", 0.0)

    def _trust_multiplier(self, score: float) -> float:
        if score < 10:
            return 0.8
        elif score < 20:
            return 0.6
        elif score < 40:
            return 0.5
        elif score < 60:
            return 0.6
        elif score < 80:
            return 0.75
        elif score < 90:
            return 0.4
        else:
            return 0.25

    def update(self, user_id: str, base_delta: float) -> float:
        """Adjust relationship score using trust multiplier and decay"""
        current = self.data.get(user_id, {
            "score": 0.0,
            "last_updated": time.time()
        })

        now = time.time()
        score = current["score"]

        # === Inactivity Decay ===
        if now - current["last_updated"] > 3 * 86400:  # 3 days
            score *= 0.98

        # === Trust-based Multiplier
        multiplier = self._trust_multiplier(score)
        adjusted_delta = base_delta * multiplier

        # === Update score
        score = max(0, min(100, score + adjusted_delta))

        current.update({
            "score": round(score, 2),
            "last_updated": now
        })

        self.data[user_id] = current
        self.save()
        return round(score, 2)

    def apply_score_delta(self, user_id: str, delta: float):
        """Apply raw delta without multiplier (for manual override cases)"""
        current = self.data.get(user_id, {
            "score": 0.0,
            "last_updated": time.time()
        })

        score = max(0, min(100, current["score"] + delta))
        current.update({
            "score": round(score, 2),
            "last_updated": time.time()
        })

        self.data[user_id] = current
        self.save()

    def get_user_relationship(self, user_id: str) -> Dict:
        return self.data.get(user_id, {})

    def register_user(self, user_id: str, name: Optional[str] = None):
        if user_id not in self.data:
            self.data[user_id] = {
                "name": name or user_id,
                "score": 0.0,
                "last_updated": time.time()
            }
            self.save()
