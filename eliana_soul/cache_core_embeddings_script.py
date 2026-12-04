"""
rebuild_embeddings.py
----------------------
Utility script for regenerating all core embeddings for Eliana.

Purpose:
    This script reloads the structured core memory file
    (`core_memory.json`) and rebuilds *all* associated embeddings
    (core values + core fragments) from scratch. It then overwrites
    `core_embeddings.json` with the newly generated embedding vectors.

    The script is intentionally separated from runtime logic so that
    embedding regeneration is always an explicit developer action,
    never an accidental side-effect of running the main system.

Important Notes:
    - The actual `OPENAI_API_KEY` must be supplied through a `.env`
      file created by the user. No credentials are included in this
      repository.
    - Only template memory structures are included publicly. The real
      production memory files are proprietary and intentionally omitted.
    - Running this script requires access to the embedding API model.

Workflow:
    1. Load environment variables from `.env`.
    2. Load the core memory structure.
    3. Generate fresh embeddings using `build_core_embeddings()`.
    4. Save them to `core_embeddings.json`.

Usage:
    Run manually when core memory content changes:

        python rebuild_embeddings.py

Dependencies:
    - resonance_engine.build_core_embeddings
    - resonance_engine.load_core_memory
    - python-dotenv for environment variable loading
"""

import json
from resonance_engine import (
    build_core_embeddings,
    load_core_memory
)
import os
from dotenv import load_dotenv

# Load environment variables (expects OPENAI_API_KEY defined by user)
load_dotenv()
print("LOADED:", os.getenv("OPENAI_API_KEY"))

# Load core memory from file
core_memory = load_core_memory("core_memory.json")

# Build fresh embeddings for all core values and core fragments
core_embeddings = build_core_embeddings(core_memory)  # NOTE: rebuilds everything cleanly

# Save the regenerated embeddings to file (overwrite existing)
with open("core_embeddings.json", "w", encoding="utf-8") as f:
    json.dump(core_embeddings, f, ensure_ascii=False, indent=2)

print("Core embeddings fully rebuilt and saved to core_embeddings.json")
