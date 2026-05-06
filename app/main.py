"""FastAPI entrypoint for the Local Experience Recommender."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agents.recommender import RecommenderAgent
from app.config import get_settings
from app.models.schemas import RecommendRequest, RecommendResponse, TravelEvent
from app.tools.history import fetch_user_history, init_db, record_event

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("local-recs")

_agent: RecommenderAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    global _agent
    if get_settings().gemini_api_key:
        _agent = RecommenderAgent()
    else:
        log.warning("GEMINI_API_KEY missing — /recommend will 503 until set.")
    yield


app = FastAPI(title="Local Experience Recommender", lifespan=lifespan)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/events", status_code=201)
async def add_event(event: TravelEvent) -> dict[str, str]:
    await record_event(event)
    return {"status": "recorded"}


@app.get("/users/{user_id}/history")
async def get_history(user_id: str, limit: int = 50) -> list[TravelEvent]:
    return await fetch_user_history(user_id, limit=limit)


@app.post("/recommend", response_model=RecommendResponse)
async def recommend(req: RecommendRequest) -> RecommendResponse:
    if _agent is None:
        raise HTTPException(503, "Recommender not initialized (missing GEMINI_API_KEY)")
    try:
        return await _agent.recommend(req)
    except Exception as exc:  # surface clean error to clients
        log.exception("recommend failed")
        raise HTTPException(500, f"recommend failed: {exc}") from exc
