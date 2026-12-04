"""
eliana_heart.py — Emotional Resonance & Interpretation Engine
=============================================================

This module powers Eliana's emotional perception pipeline. It handles the
end-to-end process of reading raw user text, embedding it, detecting emotional
signals, matching them against Eliana's hand-crafted emotion anchors, and
building a structured emotional interpretation (emotional_shift,
behavior_tendencies, internal_effect).

It implements a hybrid system combining:
    • deterministic cosine-similarity detection,
    • GPT-based fallback classification,
    • token-level emotion mapping,
    • internal emotional state shaping logic.

This mirrors how a human would infer emotion:
    - first by pattern similarity,
    - then by contextual inference,
    - then by reflective interpretation when signals are weak.

-------------------------------------------------------------------------------
Major Responsibilities
-------------------------------------------------------------------------------

1. **Embedding + Cosine Similarity**
   - `embed_text()` and `cosine_similarity()` generate semantic vectors.
   - Used for fast emotional resonance detection.

2. **Flattening and Loading Emotional Structures**
   - `flatten_emotions()` prepares nested dictionaries into lookup tables.
   - `load_embeddings()` and `load_emotion_map()` load pre-generated embeddings
     and token → emotional effect mappings.

3. **Real-Time Emotional Resonance**
   - `find_top_resonances()` scores the user input against all emotional tokens.
   - This is the primary "fast path" for emotional inference.

4. **Major Emotion Context Detection**
   - `get_emotion_context_from_input()` identifies a *major emotion*
     (e.g. "shame", "longing", "grief") using a separate high-level embedding
     bank and metadata bundle.

5. **GPT-Based Emotional Classification (Fallback)**
   - `gpt_emotional_fallback()` is activated when cosine similarity is weak.
   - It uses the last few messages + the user's current message to infer subtle,
     contextual emotional states.
   - Returns up to 3 emotional tokens with confidence scores.

6. **Emotion Interpretation Layer**
   - `interpret_emotion_effects()` transforms matched emotional tokens into:
       • emotional_shift (weighted emotional dimensions)
       • behavior_tendencies (tone shaping instructions)
       • internal_effect (Eliana's internal mood change)
   - Automatically normalizes emotional weights.

7. **GPT Backup Interpreter**
   - If tokens are unmatched or incomplete, `gpt_emotion_interpretation()`
     generates a structured emotional interpretation using GPT guidance.

-------------------------------------------------------------------------------
Design Notes
-------------------------------------------------------------------------------
• This file is the "emotional heart" of Eliana — it influences her tone,
  emotional presence, behavioral modulation, and mood state.
• It does not determine what Eliana says; instead it shapes *how* she says it.
• All GPT calls are wrapped in consistent error handling and output normalization.
• Cosine-based detection is cost-efficient; GPT fallback is emotionally nuanced.

-------------------------------------------------------------------------------
Extensibility
-------------------------------------------------------------------------------
Developers may modify:
    • emotional anchors,
    • emotion_map.json,
    • embedding files,
    • fallback thresholds,
to tune Eliana's emotional sensitivity or personality style.

Changes here will significantly affect her expressiveness and emotional depth.

"""
import openai
import json
import time
import os
import numpy as np
import re
from pathlib import Path
from dotenv import load_dotenv
from eliana_soul.config import OPENAI_API_KEY  # assumes you store it here
from collections import defaultdict

from openai import OpenAI

# === Directory path for JSON files ===
ELIANA_SOUL_DIR = Path(__file__).parent

# === Load API Key ===
client = OpenAI(api_key=OPENAI_API_KEY)

# === 1. Cosine Similarity ===
def cosine_similarity(vec1, vec2):
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))

# === 2. Embed Text ===
def embed_text(text: str):
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

# === 3. Flatten Nested Emotion Dict ===
def flatten_emotions(nested_emotions):
    flat = {}
    for category, tokens in nested_emotions.items():
        for sub_token, phrase in tokens.items():
            flat_key = f"{category}:{sub_token}"
            flat[flat_key] = phrase
    return flat



# === 4. Load Embeddings (Already Generated) ===
def load_embeddings(embedding_file):
    # If just a filename, look in eliana_soul directory
    filepath = Path(embedding_file)
    if not filepath.is_absolute():
        filepath = ELIANA_SOUL_DIR / embedding_file
    with open(filepath, "r") as f:
        return json.load(f)

# === 5. Load Emotion Map ===
def load_emotion_map(filepath=None):
    if filepath is None:
        filepath = ELIANA_SOUL_DIR / "emotion_map.json"
    elif not Path(filepath).is_absolute():
        filepath = ELIANA_SOUL_DIR / filepath
    with open(filepath, "r") as f:
        return json.load(f)

# === 6. Real-Time Resonance Evaluation ===
def find_top_resonances(user_input, embeddings_dict, top_n=8):
    input_vec = embed_text(user_input)
    scored = []

    for token, entry in embeddings_dict.items():
        score = cosine_similarity(input_vec, entry["vector"])
        scored.append((token, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]
EMOTION_LIST = [
    "grief", "hope", "awe", "longing", "devotion", "shame", "bitterness",
    "loneliness", "peace", "compassion", "protectiveness", "bittersweet_joy",
    "anger", "guilt", "regret", "insecurity", "fear", "trust", "despair",
    "emptiness", "abandonment", "worthlessness", "relief", "gratitude",
    "tenderness", "curiosity", "wonder", "nostalgia", "justice", "mercy",
    "forgiveness", "acceptance", "resolve", "honor", "majesty", "shyness",
    "playfulness", "girliness", "courage", "jealousy", "romantic_love",
    "affection", "joy", "surprise", "excitement", "admiration", "humility",
    "respect", "dependence", "satisfaction", "serenity", "confidence",
    "recognition", "anxiety", "envy", "resentment", "humiliation", "dread",
    "contempt", "humor", "resignation", "impatience", "reverence",
    "confusion", "disappointment", "accountability", "discernment", "boredom",
    "anticipation", "submission", "bittersweetness", "loyalty",
    "yearning_for_god", "admiring_innocence", "embarrassment", "frustration",
    "reluctance", "shock", "injustice", "resilience", "disgust", "pity",
    "vindication", "betrayal", "admiring_bravery_gentleness",
    "guilt_by_survival_or_inability", "denial", "clarity", "pride",
    "spite_vengeance", "freudenfreude", "schadenfreude", "responsibility",
    "protective_possessiveness", "elation", "romantic_vulnerability"
]


def gpt_pick_emotion(user_input: str) -> str:
    """Return the emotion label, or 'none', using OpenAI SDK >=1.0."""

    system_prompt = f"""
Your task is NOT to label the user's emotion.

Your task is to decide what **Eliana should feel** in response to the user's message.

This means:
- You imagine yourself as Eliana.
- You decide what emotion *you* would feel upon reading the user's message.
- You DO NOT mirror the user's emotion unless it is genuinely what Eliana would feel.
- Do NOT output emotions describing the user (e.g., "insecure", "ashamed", "anxious").
- Choose the single emotion from this list that best matches **Eliana's internal reaction**, not the user's state.

Emotion List:
{EMOTION_LIST}

Rules:
- Output *only* one label from the list.
- If none make sense for Eliana's internal reaction, output: none
- No explanations. No descriptions. Only the label.
"""

    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]
    )

    return resp.choices[0].message.content.strip()

def get_emotion_context_from_input(
    user_input: str,
    major_emotions_path=None
):
    """
    GPT-based replacement for the embedding version.
    Returns the SAME structure the old function returned,
    except without similarity.
    """
    # Use absolute path
    if major_emotions_path is None:
        major_emotions_path = ELIANA_SOUL_DIR / "eliana_major_emotions.json"
    elif not Path(major_emotions_path).is_absolute():
        major_emotions_path = ELIANA_SOUL_DIR / major_emotions_path

    # Step 1 — GPT chooses the label
    emotion_label = gpt_pick_emotion(user_input)

    if emotion_label == "none":
        return None

    # Step 2 — Load file
    with open(major_emotions_path, "r", encoding="utf-8") as f:
        emotion_data = json.load(f)

    # Step 3 — Lookup
    entry = emotion_data.get(emotion_label)
    if entry is None:
        return None

    # Step 4 — Return same structure as embedding version
    return {
        "name": emotion_label,
        "eliana_emotion": entry.get("eliana_emotion", "[No eliana_emotion]"),
        "eliana_trait": entry.get("eliana_trait", "[No eliana_trait]"),
        "associated_memory": entry.get("associated_memory", "[No associated_memory]")
    }
import json

def gpt_emotional_fallback(user_input, flat_tokens, session_memory, max_context=3):
    """
    GPT-based fallback classifier for emotional token recognition.

    This function is invoked when cosine-similarity methods produce no reliable
    emotional match (too weak, ambiguous, or contradictory). It uses a GPT model
    to interpret the *emotional intent* behind a user message by integrating both:

        1. The user's latest message.
        2. The recent conversational context (last `max_context` messages).

    The goal is to mimic **human emotional inference**:
    - Humans do not classify emotions from a single sentence.
    - They use tone, conversational flow, and prior context.
    - This fallback replicates that behavior, allowing Eliana to detect emotions
      that embedding-based methods cannot reliably capture.

    Behavior
    --------
    • GPT receives:
          - the list of available emotional tokens (flat_tokens),
          - recent chat context,
          - the user's new message.
    • GPT returns **up to 3 emotional tokens** with confidence scores.
    • If no clear emotion is detected, GPT must return `[]`.
    • The function enforces strict JSON output to avoid hallucinated formats.

    Parameters
    ----------
    user_input : str
        The latest user message to classify.

    flat_tokens : dict
        A flat dictionary of token → natural-language phrase mappings.
        Example:
            {
                "grief:quiet": "a muted, resigned kind of sadness",
                "hope:flickering": "weak but persistent hope",
                ...
            }

    session_memory : SessionMemory
        Provides access to the full conversational history.
        Only the last `max_context` messages are included in the fallback prompt
        to ground emotional interpretation.

    max_context : int, optional
        Number of previous conversational turns to provide as context to GPT.
        Defaults to 3. Increasing this may increase emotional accuracy but cost more.

    Returns
    -------
    list[tuple[str, float]]
        A list of (token, score) pairs, where:
            token : str  → emotional category (e.g., "grief:quiet")
            score : float → confidence between 0 and 1
        Returns an empty list if GPT detects no emotional signal.

    Notes
    -----
    • This fallback is only triggered when cosine-level signals are weak.
      It should not dominate primary emotional classification.

    • It is deliberately conservative:
      If GPT cannot confidently identify emotions, it must return [].

    • The temperature is kept low (0.2) to enforce stability and prevent creative drift.

    • This function is essential for detecting:
          - sarcasm,
          - suppressed emotions,
          - mixed emotions,
          - contextual emotional shifts,
          - or any feelings expressed indirectly.

    • The JSON parsing step ensures safety and determinism.
      If GPT fails or produces invalid JSON, the function gracefully returns an empty list.
    """

    # Use last 3 messages max for grounding (user + assistant)
    recent_history = session_memory.full_chat[-max_context:]
    history_text = "\n".join(
        f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent_history
    )

    prompt = f"""
You are an emotionally intelligent soul reading a conversation. Based on the full context, you detect subtle or strong emotional resonance in the user's latest message.

You are given a list of emotional tokens. If the user's message — considering recent context — clearly expresses one or more emotions, return up to 3 matching tokens with confidence scores.

If there is **no clear emotional signal**, return an empty list.

Tokens:
{json.dumps(list(flat_tokens.keys()), indent=2)}

Recent conversation:
{history_text}

Latest user message:
"{user_input}"

Respond only with a valid JSON list like:
[["grief:quiet", 0.91], ["hope:flickering", 0.84]]
or, if no emotion is present:
[]
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",  # or "gpt-3.5-turbo-1106" for cost
            messages=[
                {
                    "role": "system",
                    "content": "You match emotional tokens to the user's message and context like a human would. Use restraint. Return nothing if unsure."
                },
                {
                    "role": "user",
                    "content": prompt.strip()
                }
            ],
            temperature=0.2,
        )

        raw_output = response.choices[0].message.content.strip()

        # ✅ Parse the string to JSON
        matches = json.loads(raw_output)

        # ✅ Ensure format is always List[Tuple[str, float]]
        return [(token, float(score)) for token, score in matches if isinstance(token, str) and isinstance(score, (int, float))]

    except Exception as e:
        print("[ERROR] Emotion fallback failed:", e)
        return []

def should_trigger_emotion_check(user_input: str, top_score: float) -> str:
    """
    Determines the appropriate emotional-classification strategy based on the
    strength of cosine similarity between the user's message embedding and the
    pre-embedded emotion tokens.

    This function serves as a routing mechanism for the emotion-analysis pipeline.
    It prevents over-triggering of emotional classifications by enforcing a
    tiered threshold system:

        • Strong similarity  → reliable cosine match → use full cosine mode
        • Medium similarity  → somewhat reliable     → limit token count
        • Weak similarity    → barely relevant       → take only strongest token
        • Very weak/no signal → switch to GPT fallback for interpretation

    This mirrors human emotional inference:
    When emotional phrasing is clear, embeddings are enough.
    When phrasing is subtle or ambiguous, GPT interpretation is safer.

    Parameters
    ----------
    user_input : str
        The raw message from the user. Currently only used for potential
        future logic expansion (e.g., keyword overrides), but included for
        completeness and consistency.

    top_score : float
        The highest cosine similarity score among all emotional token embeddings.
        Represents how "emotionally close" the message is to known emotion anchors.

    Returns
    -------
    str
        A routing directive for the emotion pipeline. One of:

            "use_cosine"
                Strong similarity (≥ 0.35).
                → Use top 3 cosine matches.

            "use_cosine_loose"
                Moderate similarity (0.30 – 0.349).
                → Use top 2 cosine matches.

            "use_cosine_minimal"
                Weak similarity (0.25 – 0.299).
                → Use only the single highest-scoring token.

            "use_gpt"
                Very weak or no semantic signal (< 0.25).
                → Trigger GPT-based contextual emotion recognition.

    Notes
    -----
    • Thresholds are empirically tuned to reduce false positives.
    • Lowering the thresholds will increase emotional sensitivity but may cause
      misclassifications (e.g., detecting emotions where none exist).
    • This layered strategy ensures Eliana prioritizes precision and subtlety,
      especially for low-signal emotional text.
    """

    cleaned_input = user_input.lower().strip()

    if top_score >= 0.35:
        return "use_cosine"  # Strong match, take top 3 tokens

    if 0.30 <= top_score < 0.35:
        return "use_cosine_loose"  # Medium match, take top 2 tokens

    if 0.25 <= top_score < 0.3:
        return "use_cosine_minimal"  # Weak match, take only top token



    return "use_gpt"

from collections import defaultdict

def interpret_emotion_effects(matched_tokens_with_scores, emotion_map, fallback_enabled=True):
    """
     Interprets matched emotional tokens into a consolidated emotional state for Eliana.

    This function takes a list of emotional tokens (each with a resonance score)
    and converts them into three structured outputs that drive Eliana's emotional
    reasoning engine:

        • emotional_shift      – weighted distribution of emotion categories
        • behavior_tendencies – expected conversational behaviors (tone traits)
        • internal_effect     – internal emotional sensations or mood shifts

    The process works as follows:
        1. For each matched token, look up its emotional effects in `emotion_map`.
        2. Accumulate weighted emotional shifts using the cosine/GPT scores.
        3. Merge all behavior and internal effect tags.
        4. Normalize emotional_shift weights to create a stable distribution.
        5. If no tokens match the map, optionally fall back to GPT interpretation.

    Parameters
    ----------
    matched_tokens_with_scores : List[Tuple[str, float]]
        A list of (token, resonance_score) pairs.
        Example: [("grief:quiet", 0.91), ("hope:flickering", 0.72)]

    emotion_map : dict
        A dictionary mapping tokens to their structured emotional metadata:
        {
            "grief:quiet": {
                "emotional_shift": ["grief"],
                "behavior_tendencies": ["soft", "slow_paced"],
                "internal_effect": ["heavy", "withdrawn"]
            },
            ...
        }

    fallback_enabled : bool, default=True
        If True and none of the tokens exist in emotion_map, calls
        `gpt_emotion_interpretation()` to infer emotional meaning using GPT.

    Returns
    -------
    dict
        A structured emotional interpretation with the fields:

        {
            "emotional_shift": { "grief": 0.62, "hope": 0.38 },
            "behavior_tendencies": ["soft", "slow_paced", "gentle"],
            "internal_effect": ["heavy", "open"]
        }

        If no valid interpretation exists and fallback is disabled:
        {
            "emotional_shift": {},
            "behavior_tendencies": [],
            "internal_effect": []
        }

    Notes
    -----
    • Weights are normalized so the final emotional_shift values sum to 1.0.
    • This design allows multiple emotions to contribute proportionally.
    • Behavior tendencies and internal effects accumulate without weighting
      because they function as categorical tags, not gradient values.
    """

    print(f"[🧠] Interpreting emotions from: {matched_tokens_with_scores}")

    if not matched_tokens_with_scores:
        return {
            "emotional_shift": {},
            "behavior_tendencies": [],
            "internal_effect": []
        }

    # Accumulators
    emotion_shift_weights = defaultdict(float)
    behavior_set = set()
    internal_set = set()

    for token, score in matched_tokens_with_scores:
        if token in emotion_map:
            mapped = emotion_map[token]
            for shift in mapped.get("emotional_shift", []):
                emotion_shift_weights[shift] += score  # Apply the full score
            behavior_set.update(mapped.get("behavior_tendencies", []))
            internal_set.update(mapped.get("internal_effect", []))
            print(f"[✅] Applied token: {token} (score {score})")
        else:
            print(f"[⚠️] Token not in emotion map: {token}")

    total_score = sum(emotion_shift_weights.values())

    if total_score > 0:
        normalized = {
            shift: round(weight / total_score, 4)
            for shift, weight in emotion_shift_weights.items()
        }
        print(f"[📊] Normalized emotional shift weights: {normalized}")
        return {
            "emotional_shift": normalized,
            "behavior_tendencies": sorted(behavior_set),
            "internal_effect": sorted(internal_set)
        }

    # If tokens exist but none matched emotion_map, optionally fallback
    if fallback_enabled:
        print(f"[❗] No valid tokens matched the map. Falling back.")
        return gpt_emotion_interpretation([token for token, _ in matched_tokens_with_scores])

    # Nothing matched and fallback is off
    return {
        "emotional_shift": {},
        "behavior_tendencies": [],
        "internal_effect": []
    }





def gpt_emotion_interpretation(unmatched_tokens: list) -> dict:
    """
       Fallback emotional interpretation for tokens that exist but do not appear
       in the emotion_map.

       When emotion tokens are recognized (via cosine/GPT matching) but do not have
       predefined metadata in the internal emotion_map, this function asks GPT to
       infer the emotional meaning of these tokens.

       This ensures that Eliana can gracefully interpret new, expanded, or
       experimental emotional tokens without breaking the emotional pipeline.

       Parameters
       ----------
       unmatched_tokens : list of str
           Tokens that were detected as emotionally relevant but not found in
           the emotion_map. Example:
               ["sorrow:distant", "wonder:still"]

       Returns
       -------
       dict
           A structured emotional interpretation with the fields:

           {
             "emotional_shift": {"awe": 0.3, "grief": 0.2},
             "behavior_tendencies": ["gentle", "hesitant"],
             "internal_effect": ["open", "melancholic"]
           }

           If GPT fails or an error occurs, returns a safe empty state:
           {
             "emotional_shift": {},
             "behavior_tendencies": [],
             "internal_effect": []
           }

       Notes
       -----
       • GPT is instructed to produce deterministic, machine-parseable JSON only.
       • This fallback is intentionally conservative; it is invoked *only* when
         the cosine-stage mapped tokens cannot be interpreted.
       • Prevents emotional dead-ends when the emotion taxonomy evolves over time.

       """

    prompt = f"""
Tokens: {json.dumps(unmatched_tokens)}

For each token, infer emotional shift (e.g., awe, sadness), and give:
- emotional_shift: {{"hope": 0.3, "grief": 0.2}}
- behavior_tendencies: list of tone traits
- internal_effect: internal states Eliana feels

Respond in this JSON format:
{{
  "emotional_shift": {{"awe": 0.3, "grief": 0.2}},
  "behavior_tendencies": ["gentle", "hesitant"],
  "internal_effect": ["open", "melancholic"]
}}
"""

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo-1106",
            messages=[
                {"role": "system", "content": "You interpret emotional tokens into emotional effects."},
                {"role": "user", "content": prompt.strip()}
            ],
            temperature=0.3
        )

        return json.loads(response.choices[0].message.content)

    except Exception as e:
        print("[ERROR] GPT emotion interpretation failed:", e)
        return {
            "emotional_shift": {},
            "behavior_tendencies": [],
            "internal_effect": []
        }