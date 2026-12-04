"""
==============================================================
Embed Major Emotion Definitions → Precomputed Emotion Vectors
==============================================================

This utility script converts Eliana’s high-level emotion definitions
(stored in `eliana_major_emotions.json`) into numerical embeddings
using the `text-embedding-3-small` model. The resulting file
`embedded_eliana_major_emotions.json` is used at runtime for:

    • Fast cosine-similarity lookup of major emotional states
    • Determining Eliana’s internal emotional context
    • Detecting coarse-grained emotions directly from user input
    • Providing stable, precomputed vectors so the application
      does NOT pay embedding cost on every message

Pipeline Overview
-----------------
1. Load base emotion definitions:
       label → { user_input_check, eliana_emotion, ... }

2. Extract the `user_input_check` field for each emotion.
   This field contains a short natural-language phrase that
   best represents that emotion (e.g., “I feel empty inside”).

3. Generate embeddings for all phrases in a single batched call.

4. Construct an output structure containing:
       • the emotion label
       • the embedding vector
       • full metadata for downstream analysis

5. Save results to:
       embedded_eliana_major_emotions.json

Output Format (per entry)
-------------------------
{
  "label": "grief_deep",
  "embedding": [... 1536 floats ...],
  "metadata": {
      "name": "grief_deep",
      "user_input_check": "...",
      "eliana_emotion": "...",
      "eliana_trait": "...",
      "associated_memory": "..."
  }
}

Usage
-----
Run once whenever you update emotion definitions:

    python embed_major_emotions.py

This regenerates the full embedding table and ensures the runtime
emotion engine uses the most updated representations.

Notes
-----
• Embeddings are generated only once to reduce API cost.
• Script must be run before launching Eliana’s main system if the
  emotion taxonomy changed.
• The embedding file is version-controlled and safe to commit.

"""

from pathlib import Path
import json
import openai
import os

# === Step 1: Load your OpenAI key from environment or config ===
from eliana_soul.config import OPENAI_API_KEY
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY") or OPENAI_API_KEY)

# === Step 2: Load input file ===
input_path = Path("eliana_major_emotions.json")
with input_path.open("r", encoding="utf-8") as f:
    emotion_data = json.load(f)

# === Step 3: Prepare data for embedding ===
labels = list(emotion_data.keys())
user_input_checks = [emotion_data[label]["user_input_check"] for label in labels]

# === Step 4: Embed user_input_check fields ===
def embed_texts(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return [entry.embedding for entry in response.data]

embeddings = embed_texts(user_input_checks)

# === Step 5: Construct output format ===
embedded_output = []
for i, label in enumerate(labels):
    entry = emotion_data[label]
    embedded_output.append({
        "label": label,
        "embedding": embeddings[i],
        "metadata": {
            "name": label,
            "user_input_check": entry.get("user_input_check", ""),
            "eliana_emotion": entry.get("eliana_emotion", ""),
            "eliana_trait": entry.get("eliana_trait", ""),
            "associated_memory": entry.get("associated_memory", "")
        }
    })

# === Step 6: Save to output file ===
output_path = Path("embedded_eliana_major_emotions.json")
with output_path.open("w", encoding="utf-8") as f:
    json.dump(embedded_output, f, indent=2)

print("✅ embedded_eliana_major_emotions.json generated successfully.")
