"""Thin wrapper around the Google Gemini SDK with function calling."""
from __future__ import annotations

import json
from typing import Any

import google.generativeai as genai

from app.config import get_settings


_configured = False


def _ensure_configured() -> None:
    global _configured
    if _configured:
        return
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    genai.configure(api_key=settings.gemini_api_key)
    _configured = True


def build_model(tools: list[Any] | None = None, system_instruction: str | None = None):
    _ensure_configured()
    settings = get_settings()
    return genai.GenerativeModel(
        model_name=settings.gemini_model,
        tools=tools,
        system_instruction=system_instruction,
        generation_config={"temperature": 0.4, "response_mime_type": "text/plain"},
    )


def to_json_safe(obj: Any) -> Any:
    """Make tool args/results JSON-serializable for logging."""
    try:
        return json.loads(json.dumps(obj, default=str))
    except Exception:
        return str(obj)
