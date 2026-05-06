"""Geospatial intelligence: Geohash + GeoPandas for high-resolution POI lookup."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import geohash
import geopandas as gpd
import numpy as np
from shapely.geometry import Point

from app.config import get_settings
from app.models.schemas import POI

EARTH_RADIUS_M = 6_371_000.0


def encode_geohash(lat: float, lon: float, precision: int) -> str:
    return geohash.encode(lat, lon, precision=precision)


def neighbor_cells(cell: str) -> list[str]:
    """Return the 9-cell window (center + 8 neighbors) for radius search."""
    return [cell, *geohash.neighbors(cell)]


def haversine_m(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1r, lon1r = np.radians(lat1), np.radians(lon1)
    lat2r, lon2r = np.radians(lat2), np.radians(lon2)
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


@lru_cache(maxsize=1)
def _load_pois() -> gpd.GeoDataFrame:
    settings = get_settings()
    path = Path(settings.poi_geojson_path)
    if not path.exists():
        raise FileNotFoundError(f"POI GeoJSON not found at {path}")
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")
    precision = get_settings().recommendation_geohash_precision
    gdf["lat"] = gdf.geometry.y
    gdf["lon"] = gdf.geometry.x
    gdf["geohash"] = [
        geohash.encode(lat, lon, precision=precision)
        for lat, lon in zip(gdf["lat"], gdf["lon"])
    ]
    if "tags" not in gdf.columns:
        gdf["tags"] = [[] for _ in range(len(gdf))]
    return gdf


def reload_pois() -> None:
    _load_pois.cache_clear()


def find_nearby_pois(
    lat: float,
    lon: float,
    radius_m: int,
    categories: list[str] | None = None,
    limit: int = 50,
) -> list[POI]:
    """Geohash-prefilter then haversine-refine POIs within radius."""
    gdf = _load_pois()
    settings = get_settings()
    cell = encode_geohash(lat, lon, settings.recommendation_geohash_precision)
    candidate_cells = set(neighbor_cells(cell))

    candidates = gdf[gdf["geohash"].isin(candidate_cells)]
    if candidates.empty:
        # Fallback to coarser prefix scan
        coarse = cell[: max(3, settings.recommendation_geohash_precision - 2)]
        candidates = gdf[gdf["geohash"].str.startswith(coarse)]
    if candidates.empty:
        return []

    distances = haversine_m(
        lat, lon, candidates["lat"].to_numpy(), candidates["lon"].to_numpy()
    )
    candidates = candidates.assign(distance_m=distances)
    in_radius = candidates[candidates["distance_m"] <= radius_m]
    if categories:
        cats = {c.lower() for c in categories}
        in_radius = in_radius[in_radius["category"].str.lower().isin(cats)]
    in_radius = in_radius.sort_values("distance_m").head(limit)

    return [
        POI(
            poi_id=str(row.get("poi_id", row.get("id", f"poi-{idx}"))),
            name=str(row["name"]),
            category=str(row["category"]),
            lat=float(row["lat"]),
            lon=float(row["lon"]),
            geohash=str(row["geohash"]),
            distance_m=float(row["distance_m"]),
            tags=list(row["tags"]) if isinstance(row["tags"], list) else [],
        )
        for idx, row in in_radius.iterrows()
    ]
