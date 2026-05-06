from app.tools.geo import encode_geohash, find_nearby_pois, haversine_m
import numpy as np


def test_geohash_precision():
    assert len(encode_geohash(37.7793, -122.4194, 7)) == 7
    assert len(encode_geohash(37.7793, -122.4194, 5)) == 5


def test_haversine_known_distance():
    # SF City Hall to Ferry Building ~ 2.0 km
    d = haversine_m(37.7793, -122.4193,
                    np.array([37.7955]), np.array([-122.3937]))
    assert 1800 < d[0] < 2400


def test_find_nearby_returns_sorted_in_radius():
    pois = find_nearby_pois(lat=37.7793, lon=-122.4194, radius_m=3000, limit=10)
    assert pois, "expected at least one POI in 3km of SF City Hall"
    distances = [p.distance_m for p in pois]
    assert distances == sorted(distances)
    assert all(d <= 3000 for d in distances)
