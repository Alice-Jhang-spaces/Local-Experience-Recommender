"""User travel history (SQLite via SQLAlchemy async)."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, Integer, String, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.config import get_settings
from app.models.schemas import TravelEvent


class Base(DeclarativeBase):
    pass


class TravelEventRow(Base):
    __tablename__ = "travel_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    poi_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    category: Mapped[str] = mapped_column(String(64), index=True)
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    visited_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    intent: Mapped[str | None] = mapped_column(String(512), nullable=True)
    visit_type: Mapped[str] = mapped_column(String(16), default="visit")
    extra: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


_engine = create_async_engine(get_settings().database_url, future=True)
_Session = async_sessionmaker(_engine, expire_on_commit=False)


async def init_db() -> None:
    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def record_event(event: TravelEvent) -> None:
    async with _Session() as session:
        session.add(
            TravelEventRow(
                user_id=event.user_id,
                poi_id=event.poi_id,
                category=event.category,
                lat=event.lat,
                lon=event.lon,
                rating=event.rating,
                visited_at=event.visited_at or datetime.utcnow(),
                intent=event.intent,
                visit_type=event.visit_type,
            )
        )
        await session.commit()


async def fetch_user_history(user_id: str, limit: int = 50) -> list[TravelEvent]:
    async with _Session() as session:
        rows = (
            await session.execute(
                select(TravelEventRow)
                .where(TravelEventRow.user_id == user_id)
                .order_by(TravelEventRow.visited_at.desc().nullslast())
                .limit(limit)
            )
        ).scalars().all()
    return [
        TravelEvent(
            user_id=r.user_id,
            poi_id=r.poi_id,
            category=r.category,
            lat=r.lat,
            lon=r.lon,
            rating=r.rating,
            visited_at=r.visited_at,
            intent=r.intent,
            visit_type=r.visit_type,
        )
        for r in rows
    ]


def summarize_preferences(events: list[TravelEvent]) -> dict[str, Any]:
    """Compress raw history into a small profile the LLM can reason over."""
    if not events:
        return {"top_categories": [], "avg_rating": None, "recent_intents": []}
    cat_counts = Counter(e.category for e in events)
    rated = [e.rating for e in events if e.rating is not None]
    intents = [e.intent for e in events if e.intent]
    return {
        "top_categories": [c for c, _ in cat_counts.most_common(5)],
        "category_distribution": dict(cat_counts.most_common(10)),
        "avg_rating": round(sum(rated) / len(rated), 2) if rated else None,
        "recent_intents": intents[:5],
        "event_count": len(events),
    }
