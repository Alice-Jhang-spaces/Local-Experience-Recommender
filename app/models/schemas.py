from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class Location(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)


class RecommendRequest(BaseModel):
    user_id: str
    location: Location
    intent: str | None = Field(
        None,
        description="Real-time intent, e.g. 'looking for a quiet cafe to work'",
    )
    radius_m: int = Field(2000, ge=100, le=20000)
    limit: int = Field(5, ge=1, le=20)


class POI(BaseModel):
    poi_id: str
    name: str
    category: str
    lat: float
    lon: float
    geohash: str
    distance_m: float | None = None
    tags: list[str] = []


class Recommendation(BaseModel):
    poi: POI
    reason: str
    score: float = Field(..., ge=0, le=1)


class RecommendResponse(BaseModel):
    user_id: str
    geohash_cell: str
    privacy_group_size: int
    recommendations: list[Recommendation]
    generated_at: datetime
    model: str


class TravelEvent(BaseModel):
    """A historical travel/visit event used for personalization."""

    user_id: str
    poi_id: str | None = None
    category: str
    lat: float
    lon: float
    rating: float | None = Field(None, ge=0, le=5)
    visited_at: datetime | None = None
    intent: str | None = None
    visit_type: Literal["visit", "search", "save"] = "visit"
