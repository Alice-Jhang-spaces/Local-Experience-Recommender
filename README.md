# Local Experience Recommender

AI agent system that produces personalized, geo-contextual activity recommendations.

- **LLM-powered personalization** — Google Gemini agent with function calling, reasoning over historical preferences + real-time intent.
- **Geospatial intelligence** — Geohash-based candidate prefiltering plus GeoPandas/Shapely + haversine refinement.
- **Responsible AI & scalability** — Geohash-truncated, k-anonymous cohort grouping; raw user history is never sent to the LLM (only aggregates).

## Architecture

```
HTTP → FastAPI (app/main.py)
        └─ RecommenderAgent (app/agents/recommender.py)
              ├─ tool: get_user_profile  → history + privacy aggregation
              │     ├─ app/tools/history.py     (SQLite via SQLAlchemy async)
              │     └─ app/privacy/grouping.py  (k-anonymity over geohash cells)
              └─ tool: search_nearby     → POI lookup
                    └─ app/tools/geo.py         (Geohash + GeoPandas + haversine)
```

The agent runs a multi-turn Gemini loop: it calls `get_user_profile`, then
`search_nearby` biased by both affinities and intent, then emits a strict-JSON
list of recommendations referencing the candidate `poi_id`s it just saw.

## Quickstart

```bash
cd /Users/alice/Music/code/local-experience-recommender
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set GEMINI_API_KEY

python -m scripts.seed_history       # seed sample users
uvicorn app.main:app --reload
```

### Try it

```bash
curl -s http://localhost:8000/recommend -H 'content-type: application/json' -d '{
  "user_id": "alice",
  "location": {"lat": 37.7793, "lon": -122.4194},
  "intent": "looking for a quiet cafe to work for a couple of hours",
  "radius_m": 2000,
  "limit": 5
}' | jq
```

### Endpoints

| Method | Path                          | Purpose                          |
|--------|-------------------------------|----------------------------------|
| GET    | `/health`                     | liveness                         |
| POST   | `/events`                     | record a `TravelEvent`           |
| GET    | `/users/{user_id}/history`    | fetch raw user history (debug)   |
| POST   | `/recommend`                  | run the agent, get suggestions   |

## Privacy model

- The agent receives an **aggregated profile** (top categories, avg rating, recent intents) — never raw event rows.
- "Area signals" are only included when at least `MIN_GROUP_SIZE` distinct users share the user's coarse geohash cell (default precision 6, ~1.2 km).
- Exact coordinates are coarsened (`app/privacy/grouping.coarsen_to_cell`) before any cohort computation.

## Tests

```bash
pytest -q
```

Pure unit tests cover geohashing, haversine math, POI search, and k-anonymity gating; they don't hit the Gemini API.

## Tuning knobs (`.env`)

- `GEMINI_MODEL` — default `gemini-2.0-flash-exp` (fast + cheap).
- `RECOMMENDATION_GEOHASH_PRECISION` — POI grid resolution (7 ≈ 153 m cells).
- `PRIVACY_GEOHASH_PRECISION` — cohort cell size (6 ≈ 1.2 km).
- `MIN_GROUP_SIZE` — k for k-anonymity gate.
