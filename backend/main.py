"""
backend/main.py
===============
FastAPI entry point for Eliana Backend.

Run: cd backend && uvicorn main:app --reload --port 8000
"""

# === PATH SETUP (must be first!) ===
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).parent
PROJECT_ROOT = BACKEND_DIR.parent
ELIANA_SOUL_DIR = PROJECT_ROOT / "eliana_soul"

# Add project root for "eliana_soul.module" style imports
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(ELIANA_SOUL_DIR))

# === Now import everything else ===
import json
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import settings, validate_settings, DATA_DIR

# Import helper functions from eliana_soul
from eliana_soul.Eliana_Heart import flatten_emotions, load_embeddings, load_emotion_map


def load_static_data():
    """
    Load all static data needed for Eliana's processing.
    Uses DATA_DIR from config to find files.
    """
    print(f"  Loading from: {DATA_DIR}")

    with open(DATA_DIR / "core_embeddings.json", "r", encoding="utf-8") as f:
        core_embeddings = json.load(f)

    with open(DATA_DIR / "emotion_anchors.json", "r", encoding="utf-8") as f:
        nested_emotions = json.load(f)
    flat_anchors = flatten_emotions(nested_emotions)

    emotion_embeddings = load_embeddings(str(DATA_DIR / "eliana_emotion_embeddings.json"))
    emotion_map = load_emotion_map(str(DATA_DIR / "emotion_map.json"))

    with open(DATA_DIR / "embedded_psych_models.json", "r", encoding="utf-8") as f:
        psych_models = json.load(f)

    with open(DATA_DIR / "embedded_eliana_major_emotions.json", "r", encoding="utf-8") as f:
        major_emotions = json.load(f)

    print(f"  ✓ Loaded core embeddings: {len(core_embeddings)} items")
    print(f"  ✓ Loaded emotion anchors: {len(flat_anchors)} emotions")
    print(f"  ✓ Loaded emotion embeddings: {len(emotion_embeddings)} vectors")
    print(f"  ✓ Loaded psych models: {len(psych_models)} models")
    print(f"  ✓ Loaded major emotions: {len(major_emotions)} clusters")

    return {
        "core_embeddings": core_embeddings,
        "flat_anchors": flat_anchors,
        "emotion_embeddings": emotion_embeddings,
        "emotion_map": emotion_map,
        "psych_models": psych_models,
        "major_emotions": major_emotions
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown."""
    print("=" * 50)
    print("Starting Eliana Backend...")
    print("=" * 50)

    validate_settings()

    print("Loading static data...")
    static_data = load_static_data()
    app.state.static_data = static_data
    print(f"✅ Loaded {len(static_data)} datasets")

    print("=" * 50)
    print(f"Server ready | Port: {settings.port}")
    print("=" * 50)

    yield

    print("Shutting down...")


app = FastAPI(
    title="Eliana API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.debug else None,
    redoc_url=None
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_middleware(request: Request, call_next) -> Response:
    """Add request ID and timing."""
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    request.state.request_id = request_id

    response = await call_next(request)

    duration_ms = int((time.perf_counter() - start) * 1000)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Processing-Time"] = str(duration_ms)

    return response


# Health endpoints
@app.get("/")
async def root():
    return {
        "service": "Eliana API",
        "version": "1.0.0",
        "status": "running",
        "environment": settings.environment
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "region": settings.fly_region
    }


@app.get("/health/deep")
async def deep_health(request: Request):
    static_data = getattr(request.app.state, "static_data", None)
    return {
        "status": "healthy" if static_data else "degraded",
        "static_data_loaded": bool(static_data),
        "datasets": len(static_data) if static_data else 0
    }


@app.get("/v1/status")
async def api_status():
    return {
        "api_version": "v1",
        "limits": {
            "sessions_per_user": settings.max_sessions_per_user,
            "messages_per_session": settings.max_messages_per_session,
            "requests_per_minute": settings.rate_limit_per_minute
        }
    }


# Global error handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    print(f"[{request_id}] Error: {exc}")

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": str(exc) if settings.debug else "Something went wrong.",
            "request_id": request_id
        }
    )


# Register API routes
from api.routes import sessions, chat

app.include_router(sessions.router, prefix="/v1")
app.include_router(chat.router, prefix="/v1")

# DEV ONLY: Test route without auth (remove before production!)
if settings.environment == "development":
    from api.routes import test_chat

    app.include_router(test_chat.router, prefix="/v1")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=settings.port, reload=True)