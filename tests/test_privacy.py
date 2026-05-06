from datetime import datetime

from app.models.schemas import TravelEvent
from app.privacy.grouping import coarsen_to_cell, k_anonymous_group


def _ev(user_id: str, category: str, lat=37.78, lon=-122.41) -> TravelEvent:
    return TravelEvent(user_id=user_id, category=category, lat=lat, lon=lon,
                       visited_at=datetime.utcnow())


def test_coarse_cell_is_shorter_than_fine():
    coarse = coarsen_to_cell(37.7793, -122.4194, precision=5)
    fine = coarsen_to_cell(37.7793, -122.4194, precision=8)
    assert len(coarse) == 5 and len(fine) == 8
    assert fine.startswith(coarse)


def test_k_anonymity_suppresses_when_below_threshold():
    user_events = [_ev("alice", "cafe")]
    cohort = [_ev("alice", "cafe")]  # only one user
    result = k_anonymous_group(user_events, cohort, k=5)
    assert result["k_satisfied"] is False
    assert result["popular_categories_in_area"] == []


def test_k_anonymity_passes_when_cohort_large_enough():
    user_events = [_ev("alice", "cafe")]
    cohort = [_ev(f"u{i}", "cafe") for i in range(6)]
    result = k_anonymous_group(user_events, cohort, k=5)
    assert result["k_satisfied"] is True
    assert "cafe" in result["popular_categories_in_area"]
