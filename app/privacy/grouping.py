"""Responsible AI: localized data grouping (geohash-based k-anonymity)."""
from __future__ import annotations

from collections import Counter
from typing import Any

import geohash

from app.config import get_settings
from app.models.schemas import TravelEvent


def coarsen_to_cell(lat: float, lon: float, precision: int | None = None) -> str:
    """Truncate exact coords to a coarser geohash cell for privacy."""
    p = precision or get_settings().privacy_geohash_precision
    return geohash.encode(lat, lon, precision=p)


def k_anonymous_group(
    user_events: list[TravelEvent],
    cohort_events: list[TravelEvent],
    k: int | None = None,
) -> dict[str, Any]:
    """Build a localized, aggregated profile.

    The user's individual events are never sent to the LLM raw; instead we send
    aggregated stats over a cohort sharing the same coarse geohash cell. If the
    cohort is smaller than `k`, we fall back to category-only signals (no geo).
    """
    settings = get_settings()
    k = k or settings.min_group_size

    cohort_size = len({e.user_id for e in cohort_events})
    cat_counts = Counter(e.category for e in cohort_events)
    user_cats = Counter(e.category for e in user_events)

    if cohort_size < k:
        return {
            "k_satisfied": False,
            "cohort_size": cohort_size,
            "popular_categories_in_area": [],
            "user_category_affinity": [c for c, _ in user_cats.most_common(5)],
            "note": (
                f"Cohort below k={k}; suppressing area-level signals to protect privacy."
            ),
        }

    return {
        "k_satisfied": True,
        "cohort_size": cohort_size,
        "popular_categories_in_area": [c for c, _ in cat_counts.most_common(5)],
        "user_category_affinity": [c for c, _ in user_cats.most_common(5)],
    }
