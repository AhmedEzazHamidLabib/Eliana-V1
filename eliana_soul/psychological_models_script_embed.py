"""
===============================================================
Psychological Model Embedding Generator
===============================================================

Purpose
-------
This script converts a set of human-defined psychological models into an
embedding-indexed format suitable for fast similarity search inside the
Eliana soul framework.

It loads `psychological_models.json`, embeds each model’s textual
"description" using `text-embedding-3-small`, and produces a structured
output file: `embedded_psych_models.json`.

This embedded file is later used by:
    • the psychological-pattern resonance engine
    • session-level personality tracing
    • Eliana’s internal reflection and analysis modules

Pipeline Overview
-----------------
1. Load raw psychological model definitions:
       {
           "Hypervigilance": {
               "description": "...",
               "root_cause": "...",
               "therapist_fix": "...",
               "eliana_assistance": "..."
           },
           ...
       }

2. Extract the `description` field for embedding.
   (This ensures similarity search is grounded in the core theory text.)

3. Generate embeddings using `text-embedding-3-small`.

4. Construct a clean structure for each model:
       {
           "label": "Hypervigilance",
           "embedding": [...],
           "metadata": {
               "description": "...",
               "root_cause": "...",
               "therapist_fix": "...",
               "eliana_assistance": "..."
           }
       }

5. Save the final list of entries to `embedded_psych_models.json`.

Output
------
`embedded_psych_models.json` is used by runtime functions such as
`get_matching_patterns()` to compute similarity between user text and
psychological patterns, enabling Eliana to detect underlying cognitive
themes with high precision.

Environment
-----------
Requires OPENAI_API_KEY in environment or eliana_soul.config.

Usage
-----
Run directly:
    python embed_psych_models.py

Produces:
    embedded_psych_models.json

===============================================================
"""

import openai
import os
import json

from eliana_soul.config import OPENAI_API_KEY

# === Load your OpenAI key from environment ===

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY")or OPENAI_API_KEY)

# === Step 1: Load input file ===
with open("psychological_models.json", "r", encoding="utf-8") as f:
    models = json.load(f)

# === Step 2: Prepare data ===
labels = list(models.keys())
descriptions = [models[label]["description"] for label in labels]

# === Step 3: Embed using new SDK ===
def embed_texts(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return [entry.embedding for entry in response.data]

embeddings = embed_texts(descriptions)

# === Step 4: Build output ===
embedded_output = []
for i, label in enumerate(labels):
    entry = models[label]
    embedded_output.append({
        "label": label,
        "embedding": embeddings[i],
        "metadata": {
            "description": entry.get("description", ""),
            "root_cause": entry.get("root_cause", ""),
            "therapist_fix": entry.get("therapist_fix", ""),
            "eliana_assistance": entry.get("eliana_assistance", "")
        }
    })

# === Step 5: Save output ===
with open("embedded_psych_models.json", "w", encoding="utf-8") as f:
    json.dump(embedded_output, f, indent=2)

print("✅ embedded_psych_models.json generated successfully.")
