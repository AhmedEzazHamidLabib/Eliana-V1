"""
backend/utils/helpers.py
========================
Utility functions: math, JSON, logging.
"""

import json
import re
import time
from typing import Any, Dict, List, Optional

import numpy as np


# ============================================
# MATH UTILITIES
# ============================================

def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a = np.array(vec1, dtype=np.float32)
    b = np.array(vec2, dtype=np.float32)
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def batch_cosine_similarity(query: List[float], corpus: List[List[float]]) -> List[float]:
    """Compute cosine similarity between query and multiple vectors."""
    if not corpus:
        return []
    q = np.array(query, dtype=np.float32)
    c = np.array(corpus, dtype=np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return [0.0] * len(corpus)
    q_normalized = q / q_norm
    c_norms = np.linalg.norm(c, axis=1, keepdims=True)
    c_norms = np.where(c_norms == 0, 1, c_norms)
    c_normalized = c / c_norms
    return np.dot(c_normalized, q_normalized).tolist()


def top_k_by_score(items: List[Dict], score_key: str = "score", k: int = 3, threshold: float = 0.0) -> List[Dict]:
    """Get top K items by score."""
    filtered = [i for i in items if i.get(score_key, 0) > threshold]
    return sorted(filtered, key=lambda x: x.get(score_key, 0), reverse=True)[:k]


def clamp(value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Clamp value to range."""
    return max(min_val, min(max_val, value))


# ============================================
# JSON UTILITIES
# ============================================

def safe_parse_json(text: str, default: Any = None) -> Any:
    """Safely parse JSON with auto-repair for LLM outputs."""
    if not text or not text.strip():
        return default
    
    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Clean markdown code blocks
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", text.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    cleaned = re.sub(r",\s*([\]}])", r"\1", cleaned)  # Trailing commas
    
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    
    # Try to extract JSON object/array
    match = re.search(r"[\[{][\s\S]*[\]}]", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    
    return default


# ============================================
# TIMER UTILITY
# ============================================

class Timer:
    """Simple timer for measuring execution time."""
    
    def __init__(self):
        self.start_time = 0
        self.end_time = 0
    
    def __enter__(self):
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, *args):
        self.end_time = time.perf_counter()
    
    @property
    def elapsed_ms(self) -> int:
        end = self.end_time if self.end_time else time.perf_counter()
        return int((end - self.start_time) * 1000)


# ============================================
# LOGGING (simple print-based for now)
# ============================================

DEBUG = True


def log(label: str, data: Any = None) -> None:
    """Simple debug logging."""
    if DEBUG:
        if data is not None:
            print(f"[DEBUG] {label}: {data}")
        else:
            print(f"[DEBUG] {label}")
