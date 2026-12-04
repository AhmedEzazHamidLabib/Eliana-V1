"""
=====================================================================
Psychological Pattern Matching — Runtime Similarity Engine
=====================================================================

Purpose
-------
This module performs real-time psychological-pattern detection based on
cosine similarity between the user's input embedding and a library of
pre-embedded psychological models (`embedded_psych_models.json`).

It is used during:
    • Session memory updates
    • Personality trace logs
    • Eliana’s emotional-context interpretation
    • Internal reflection and meta-analysis

Core Functions
--------------
1. embed_input(text)
       → Converts user text into an embedding.

2. get_matching_patterns(user_input, psych_models, threshold, top_k)
       → Computes similarity between input and every psychological model.
       → Returns top matches (score + metadata + normalized percent).

3. load_embedded_patterns()
       → Loads pre-embedded psychological model definitions.

4. cosine_similarity(a, b)
       → Computes vector-space similarity.

Output Format
-------------
Each matched psychological pattern entry returned is:
    {
        "label": "...",
        "score": float,
        "percent": float,
        "metadata": {
            "description": "...",
            "root_cause": "...",
            "therapist_fix": "...",
            "eliana_assistance": "..."
        }
    }

These results are fed directly into Eliana’s:
    • interpretation engine,
    • emotional state controller,
    • session-summary generator,
    • internal moral/emotional reflection.

Dependencies
------------
Requires OPENAI_API_KEY in environment.
Embeddings use `text-embedding-3-small`.

=====================================================================
"""

import json
import numpy as np
from openai import OpenAI
import os
from dotenv import load_dotenv
from typing import List, Dict, Tuple, Optional, Any
# === Load key and client ===
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# === Cosine similarity ===
def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# === Embed input text ===
def embed_input(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=[text]
    )
    return response.data[0].embedding

# === Load embedded patterns from file ===
def load_embedded_patterns(file_path="embedded_psych_models.json"):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

# === Get relevant patterns with normalized weights ===
def get_matching_patterns(
    user_input: str,
    psych_models: List[Dict],
    threshold: float = 0.85,
    top_k: int = 1
):
    """
    Compute similarity between user input and embedded psychological models.

    STRICT BEHAVIOR:
    • Only returns patterns with score >= threshold.
    • Soft resonance is completely ignored (not logged, not returned).
    • If nothing clears the threshold → returns [].

    Returns:
        A list of up to `top_k` strong matches containing:
            - label
            - score (raw cosine similarity)
            - percent (relative weight among returned matches only)
            - metadata
    """

    input_embedding = embed_input(user_input)
    strong_matches = []

    print(f"[🔎] Debug: Psychological match check")
    print(f"[🔧] Active threshold: {threshold}")

    for entry in psych_models:
        score = cosine_similarity(input_embedding, entry["embedding"])
        print(f"[🧠] {entry['label']} → Score: {score:.4f}")

        # HARD GATE — NO SOFT RETURNS
        if score >= threshold:
            strong_matches.append({
                "label": entry["label"],
                "score": score,
                "metadata": entry["metadata"]
            })

    if not strong_matches:
        print("[⛔] No psychological patterns exceeded threshold.\n")
        return []

    # Sort by strength and cap at top_k
    strong_matches.sort(key=lambda x: x["score"], reverse=True)
    strong_matches = strong_matches[:top_k]

    # Normalize percent ONLY among strong matches
    total_score = sum(m["score"] for m in strong_matches)
    for m in strong_matches:
        m["percent"] = round((m["score"] / total_score) * 100, 2)

    return strong_matches