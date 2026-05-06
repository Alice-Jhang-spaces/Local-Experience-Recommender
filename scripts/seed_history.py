"""Seed sample user travel history into SQLite."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

from app.models.schemas import TravelEvent
from app.tools.history import init_db, record_event

NOW = datetime.utcnow()

SAMPLES = [
    # alice — cafe + bakery lover
    TravelEvent(user_id="alice", category="cafe", lat=37.7793, lon=-122.4194,
                rating=4.7, visited_at=NOW - timedelta(days=2),
                intent="morning work session"),
    TravelEvent(user_id="alice", category="cafe", lat=37.7766, lon=-122.4108,
                rating=4.5, visited_at=NOW - timedelta(days=10)),
    TravelEvent(user_id="alice", category="bakery", lat=37.7614, lon=-122.4244,
                rating=4.8, visited_at=NOW - timedelta(days=5)),
    TravelEvent(user_id="alice", category="park", lat=37.7596, lon=-122.4276,
                rating=4.6, visited_at=NOW - timedelta(days=20)),

    # bob — museum + restaurant explorer
    TravelEvent(user_id="bob", category="museum", lat=37.7857, lon=-122.4014,
                rating=4.4, visited_at=NOW - timedelta(days=3)),
    TravelEvent(user_id="bob", category="restaurant", lat=37.7727, lon=-122.4226,
                rating=4.9, visited_at=NOW - timedelta(days=7),
                intent="anniversary dinner"),
    TravelEvent(user_id="bob", category="bookstore", lat=37.7975, lon=-122.4065,
                rating=4.2, visited_at=NOW - timedelta(days=14)),
]


async def main() -> None:
    await init_db()
    for ev in SAMPLES:
        await record_event(ev)
    print(f"seeded {len(SAMPLES)} events")


if __name__ == "__main__":
    asyncio.run(main())
