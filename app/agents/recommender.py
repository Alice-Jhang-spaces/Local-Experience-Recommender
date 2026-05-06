"""RecommenderAgent: Gemini-driven loop that uses geo + history + privacy tools."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

import google.generativeai as genai
from google.generativeai.types import FunctionDeclaration, Tool

from app.config import get_settings
from app.models.schemas import (
    POI,
    Location,
    Recommendation,
    RecommendRequest,
    RecommendResponse,
)
from app.privacy.grouping import coarsen_to_cell, k_anonymous_group
from app.tools.gemini_client import build_model
from app.tools.geo import find_nearby_pois
from app.tools.history import fetch_user_history, summarize_preferences

log = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = """You are a Local Experience Recommender agent.

Goal: produce 3-5 personalized POI recommendations near the user's current
location based on (a) their historical preferences and (b) any real-time intent.

You have these tools:
  - get_user_profile(user_id): aggregated, privacy-respecting preferences.
  - search_nearby(lat, lon, radius_m, categories?): nearby POIs with distance.

Workflow:
  1. Call get_user_profile to learn the user's category affinities.
  2. Call search_nearby — bias `categories` toward the affinities AND the intent.
  3. Pick the best 3-5 POIs and return STRICT JSON of the form:
     {"recommendations": [{"poi_id": "...", "reason": "...", "score": 0.0-1.0}]}
  Reasons must reference both the user's history and the local context.

Responsible AI: never echo raw user history; reason from the aggregated profile.
"""


class RecommenderAgent:
    def __init__(self) -> None:
        self._tool = Tool(
            function_declarations=[
                FunctionDeclaration(
                    name="get_user_profile",
                    description=(
                        "Aggregated, k-anonymous preference profile for a user. "
                        "Returns top categories and area-level popular categories."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {"user_id": {"type": "string"}},
                        "required": ["user_id"],
                    },
                ),
                FunctionDeclaration(
                    name="search_nearby",
                    description="Find POIs within radius_m of (lat, lon).",
                    parameters={
                        "type": "object",
                        "properties": {
                            "lat": {"type": "number"},
                            "lon": {"type": "number"},
                            "radius_m": {"type": "integer"},
                            "categories": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "limit": {"type": "integer"},
                        },
                        "required": ["lat", "lon", "radius_m"],
                    },
                ),
            ]
        )
        self._model = build_model(
            tools=[self._tool], system_instruction=SYSTEM_INSTRUCTION
        )

    async def _dispatch(
        self, name: str, args: dict[str, Any], req: RecommendRequest
    ) -> dict[str, Any]:
        if name == "get_user_profile":
            user_events = await fetch_user_history(args["user_id"])
            cell = coarsen_to_cell(req.location.lat, req.location.lon)
            cohort: list = []
            for ev in user_events:
                ev_cell = coarsen_to_cell(ev.lat, ev.lon)
                if ev_cell == cell:
                    cohort.append(ev)
            profile = summarize_preferences(user_events)
            anon = k_anonymous_group(user_events, cohort)
            return {"profile": profile, "area_signals": anon, "geohash_cell": cell}

        if name == "search_nearby":
            pois = find_nearby_pois(
                lat=args["lat"],
                lon=args["lon"],
                radius_m=int(args["radius_m"]),
                categories=args.get("categories"),
                limit=int(args.get("limit", 25)),
            )
            return {"pois": [p.model_dump() for p in pois]}

        return {"error": f"unknown tool {name}"}

    async def recommend(self, req: RecommendRequest) -> RecommendResponse:
        settings = get_settings()
        cell = coarsen_to_cell(req.location.lat, req.location.lon)
        candidate_index: dict[str, POI] = {}

        chat = self._model.start_chat()
        prompt = (
            f"User {req.user_id} is at lat={req.location.lat}, lon={req.location.lon}. "
            f"Search radius: {req.radius_m}m. Desired count: {req.limit}. "
            f"Real-time intent: {req.intent or '(none provided)'}. "
            "Use the tools, then respond with the JSON object only."
        )
        response = await chat.send_message_async(prompt)

        for _ in range(6):  # safety bound on tool-call hops
            calls = [
                p.function_call
                for p in response.candidates[0].content.parts
                if getattr(p, "function_call", None) and p.function_call.name
            ]
            if not calls:
                break

            tool_responses = []
            for call in calls:
                args = {k: v for k, v in call.args.items()} if call.args else {}
                result = await self._dispatch(call.name, args, req)
                if call.name == "search_nearby":
                    for poi_dict in result.get("pois", []):
                        candidate_index[poi_dict["poi_id"]] = POI(**poi_dict)
                tool_responses.append(
                    genai.protos.Part(
                        function_response=genai.protos.FunctionResponse(
                            name=call.name, response=result
                        )
                    )
                )
            response = await chat.send_message_async(tool_responses)

        text = self._extract_text(response)
        if not text:
            # Fallback: explicitly ask for the JSON now that tools are done.
            followup = await chat.send_message_async(
                "Now respond with ONLY the JSON object: "
                '{"recommendations":[{"poi_id":"...","reason":"...","score":0.0-1.0}]}. '
                "Use poi_ids from the search_nearby results you saw."
            )
            text = self._extract_text(followup)
        recommendations = self._parse_recommendations(text, candidate_index, req.limit)

        # Privacy stat: how many of the user's events fall in this cell
        cohort_size = len(
            [e for e in await fetch_user_history(req.user_id) if coarsen_to_cell(e.lat, e.lon) == cell]
        )

        return RecommendResponse(
            user_id=req.user_id,
            geohash_cell=cell,
            privacy_group_size=cohort_size,
            recommendations=recommendations,
            generated_at=datetime.utcnow(),
            model=settings.gemini_model,
        )

    @staticmethod
    def _extract_text(response) -> str:
        """Safely pull text out of a Gemini response without using `.text`.

        The `.text` accessor raises when a candidate contains only function-call
        or thought parts. We iterate parts manually and concatenate any text.
        """
        try:
            parts = response.candidates[0].content.parts
        except (AttributeError, IndexError):
            return ""
        chunks: list[str] = []
        for p in parts:
            t = getattr(p, "text", None)
            if t:
                chunks.append(t)
        return "".join(chunks).strip()

    @staticmethod
    def _parse_recommendations(
        text: str, candidate_index: dict[str, POI], limit: int
    ) -> list[Recommendation]:
        if not text:
            return []
        # Strip code fences if present
        cleaned = text.strip().lstrip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip("`").strip()
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            log.warning("Model returned non-JSON; returning empty recs. Raw: %r", text[:200])
            return []
        out: list[Recommendation] = []
        for item in data.get("recommendations", [])[:limit]:
            pid = item.get("poi_id")
            poi = candidate_index.get(pid)
            if not poi:
                continue
            out.append(
                Recommendation(
                    poi=poi,
                    reason=str(item.get("reason", "")),
                    score=float(item.get("score", 0.5)),
                )
            )
        return out
