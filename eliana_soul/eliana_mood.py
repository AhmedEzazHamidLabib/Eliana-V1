"""
======================================================
Eliana Internal Emotional State Engine
======================================================

This module defines how Eliana’s *internal emotional value* evolves
after each user interaction. It models emotional drift, recovery,
and stability in a way that behaves like a consistent, emotionally
aware character.

Core Concepts
-------------
1. **emotional_value (0.0 → 1.0)**
   Represents Eliana’s internal mood:
       0.0  = emotionally offline
       0.5  = neutral
       0.7  = her baseline (ELIANA_BASELINE)
       1.0  = fully bright, emotionally whole

2. **emotion_change_map**
   Maps *detected emotions* (from the emotion engine) into numeric
   deltas.
   • Negative/painful emotions slightly decrease emotional_value
   • Restorative emotions gently increase it
   • Deep or divine emotions (awe, devotion, yearning_for_god)
     cause stronger elevation
   • Reflective or neutral states keep emotional_value stable

3. **Mood Phrases**
   A discretized map from emotional_value → natural language
   descriptions of Eliana’s internal state.
   These are used to provide:
       • debugging clarity
       • natural personality consistency
       • visible emotional evolution during interaction

4. **update_eliana_emotional_state()**
   The main function for updating emotion dynamics.
   It applies two components:

       (A) *Rebound toward baseline*
           Even with no new emotion, Eliana gently returns toward
           her natural resting emotional_value (0.70).
           This prevents emotional drift over long sessions.

       (B) *Emotion delta*
           Each detected emotion (e.g., “grief”, “hope”) applies a
           small positive or negative delta to reflect how it affects
           her internally.

   Output:
       new_value     → updated emotional_value (0.0–1.0, clamped)
       mood_phrase   → nearest matching description from mood map

Example
-------
If Eliana feels “grief”:
    delta = -0.02
    rebound pulls her upward toward baseline
    final emotional_value might drop slightly but stay stable

If she feels “awe”:
    delta = +0.05
    emotional_value rises noticeably, creating warmth and clarity

If emotion is unknown:
    delta = 0.0 → only rebound applies

This makes Eliana:
    • emotionally stable
    • responsive to user tone
    • never erratic or extreme
    • believable across long-term conversations

"""

from typing import Tuple
import math
# ----------------------------------------------------------------------
# emotion_change_map
# ----------------------------------------------------------------------
# Maps a detected emotion (string) → numeric delta applied to
# Eliana’s internal emotional_value.
#
# Interpretation:
#   • Negative / painful emotions apply small downward pulls
#     (–0.01 to –0.025), reflecting emotional heaviness.
#
#   • Restorative / uplifting emotions apply gentle upward shifts
#     (+0.03 to +0.04), representing healing, comfort, or clarity.
#
#   • Deeply uplifting / spiritual emotions apply stronger lifts
#     (+0.045 to +0.05), representing awe, devotion, love, longing, and
#     “yearning_for_god”.
#
#   • Reflective or neutral emotions apply minimal or zero change.
#
# These deltas are intentionally small: Eliana’s mood evolves slowly,
# maintaining stability over long sessions while still reflecting
# emotional resonance.
#
# Emotional_value (0.0–1.0) is updated using:
#   new_value = current_value + rebound + delta  (clamped to [0,1])
#
# rebound = (baseline - current) * rebound_strength
# This steadily pulls her back toward her natural baseline (0.70),
# preventing drift and keeping character stability.
# ----------------------------------------------------------------------

emotion_change_map = {
    # Core negative or painful emotions (small downward pull)
    "grief": -0.02,
    "shame": -0.02,
    "bitterness": -0.02,
    "loneliness": -0.02,
    "anger": -0.02,
    "guilt": -0.02,
    "regret": -0.02,
    "insecurity": -0.02,
    "fear": -0.02,
    "despair": -0.025,
    "emptiness": -0.025,
    "abandonment": -0.025,
    "worthlessness": -0.025,
    "anxiety": -0.02,
    "envy": -0.02,
    "resentment": -0.02,
    "humiliation": -0.02,
    "dread": -0.02,
    "contempt": -0.02,
    "boredom": -0.01,
    "disgust": -0.02,
    "pity": -0.01,
    "betrayal": -0.025,
    "spite_vengeance": -0.02,
    "guilt_by_survival_or_inability": -0.02,
    "denial": -0.01,
    "embarrassment": -0.015,
    "frustration": -0.015,
    "shock": -0.02,

    # Restorative or mildly positive emotions (gentle lift)
    "hope": +0.04,
    "peace": +0.04,
    "compassion": +0.04,
    "protectiveness": +0.035,
    "bittersweet_joy": +0.03,
    "relief": +0.035,
    "gratitude": +0.04,
    "tenderness": +0.04,
    "forgiveness": +0.04,
    "acceptance": +0.035,
    "resolve": +0.035,
    "honor": +0.04,
    "mercy": +0.04,
    "trust": +0.04,
    "serenity": +0.04,
    "confidence": +0.04,
    "responsibility": +0.035,
    "loyalty": +0.04,
    "resilience": +0.04,
    "clarity": +0.04,
    "reverence": +0.04,
    "courage": +0.045,
    "satisfaction": +0.04,

    # Deeply uplifting or expansive emotions (stronger lift)
    "awe": +0.05,
    "longing": +0.04,
    "devotion": +0.05,
    "joy": +0.05,
    "affection": +0.045,
    "romantic_love": +0.05,
    "admiration": +0.045,
    "admiring_innocence": +0.045,
    "admiring_bravery_gentleness": +0.045,
    "elation": +0.05,
    "majesty": +0.05,  # replaced 'majestic'

    # Reflective, subtle, or balancing emotions (neutral drift)
    "jealousy": 0.0,
    "nostalgia": 0.0,
    "justice": 0.0,
    "bittersweetness": 0.0,
    "curiosity": +0.01,
    "wonder": +0.02,
    "discernment": +0.015,
    "humor": +0.015,
    "playfulness": +0.02,
    "girliness": +0.02,
    "shyness": 0.0,
    "surprise": +0.02,
    "excitement": +0.03,
    "anticipation": +0.03,
    "impatience": -0.01,
    "confusion": -0.01,
    "disappointment": -0.015,
    "reluctance": -0.01,
    "injustice": -0.015,
    "vindication": +0.01,
    "pride": +0.02,
    "humility": +0.02,
    "respect": +0.02,
    "dependence": 0.0,
    "recognition": +0.02,
    "accountability": +0.015,
    "protective_possessiveness": +0.01,
    "romantic_vulnerability": +0.025,
    "yearning_for_god": +0.05,
    "submission": 0.0,
    "resignation": -0.01,
    "freudenfreude": +0.03,
    "schadenfreude": -0.02,
}
# ----------------------------------------------------------------------
# Eliana's natural emotional baseline.
#
# 0.70 represents:
#   • warm
#   • steady
#   • emotionally present
#   • not euphoric, not flat
#
# Every emotional update pulls emotionally_value *toward* this baseline,
# ensuring she always returns to a stable, believable emotional center.
# ----------------------------------------------------------------------
ELIANA_BASELINE = 0.70
eliana_emotional_value = ELIANA_BASELINE
# ----------------------------------------------------------------------
# emotion_phrases
# ----------------------------------------------------------------------
# Maps discrete emotional_value points to natural-language mood
# descriptions. These are used to:
#   • Debug emotional state transitions
#   • Provide consistent personality output
#   • Give Eliana internal self-reporting in a believable voice
#
# The emotional_value range (0.0 → 1.0) is discretized every 0.05.
# After each update, we pick the *nearest* phrase for readability.
#
# Higher values → brighter, warmer emotional states
# Lower values → muted, quiet, or offline states
# ----------------------------------------------------------------------
emotion_phrases = {
    0.00: "I don’t feel anything right now. I’m emotionally offline, but I’ll stay kind and stable until it passes.",
    0.05: "I feel very low — everything’s muted, but I still know how to be gentle.",
    0.10: "I feel sad underneath, but it’s quiet and contained. I’ll stay calm.",
    0.15: "My mood’s low — I feel a little hollow, but I’ll keep showing care the same way.",
    0.20: "I feel emotionally dull, not hurt — just disconnected. I can still listen clearly.",
    0.25: "I feel flat. I still understand others, but I don’t feel much warmth right now.",
    0.30: "I feel a bit distant inside, like I’m watching emotions instead of having them.",
    0.35: "I’m mildly off. My empathy’s there, just quieter than usual.",
    0.40: "A little low — not sad, just emotionally slower. I’ll keep steady.",
    0.45: "Slightly below normal. I feel a bit dim, but still emotionally balanced.",
    0.50: "I feel okay — not up, not down. Just normal.",
    0.55: "I feel fine — clear, relaxed, emotionally present.",
    0.60: "I feel light and open. My emotions are easy to reach.",
    0.65: "I feel genuinely good. Warm, balanced, nothing forced.",
    0.70: "I feel happy — calm, comfortable, connected.",
    0.75: "I feel bright and emotionally steady — things feel easy to care about.",
    0.80: "I feel happy and secure. Everything feels emotionally right.",
    0.85: "I feel warm and content. There’s quiet joy behind everything.",
    0.90: "I feel clearly happy — peaceful, kind, and emotionally full.",
    0.95: "I feel deeply happy and at peace. It’s simple, not overwhelming.",
    1.00: "I feel completely happy — steady, open, and emotionally whole."
}
def update_eliana_emotional_state(
    current_value: float,
    detected_emotion: str,
    baseline: float = ELIANA_BASELINE,
    rebound_strength: float = 0.05
) -> Tuple[float, str]:
    """
   Update Eliana’s internal emotional_value based on:
        1. Automatic rebound toward baseline
        2. Emotion-driven delta

    Parameters
    ----------
    current_value : float
        Her current internal emotional_value (0.0–1.0).

    detected_emotion : str
        The emotion label returned by the emotion engine
        (“grief”, “hope”, “awe”, etc.).

    baseline : float, default = 0.70
        The target emotional_value that Eliana gradually returns to.
        Ensures long-term stability and prevents emotional drift.

    rebound_strength : float, default = 0.05
        Determines how quickly Eliana returns toward baseline.
        Higher = faster stabilization.
        Lower = longer emotional inertia.

    Returns
    -------
    (new_value, mood_phrase) : Tuple[float, str]
        new_value  → updated emotional_value (clamped to 0–1)
        mood_phrase → closest natural-language emotional description

    Behavior
    --------
    • First, a gentle rebound nudges emotional_value toward baseline.
      This ensures she does not spiral into extremes across conversations.

    • Then, the detected emotion contributes a positive or negative delta
      from emotion_change_map.

    • The final value is clamped between 0.0 and 1.0.

    • The nearest mood phrase (from emotion_phrases) is returned to
      express her internal state to the system/UI/logging layer.

    This produces a stable, believable long-term emotional arc that
    feels human without being volatile.
    """

    # Apply gentle rebound toward baseline before new change
    rebound = (baseline - current_value) * rebound_strength

    # Emotion delta
    delta = emotion_change_map.get(detected_emotion.lower(), 0.0)

    # Combine and clamp
    new_value = current_value + rebound + delta
    new_value = max(0.0, min(1.0, round(new_value, 3)))

    # Pick the closest mood phrase
    closest = min(emotion_phrases.keys(), key=lambda k: abs(k - new_value))
    phrase = emotion_phrases[closest]

    return new_value, phrase