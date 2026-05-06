from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    database_url: str = "sqlite+aiosqlite:///./data/users.db"
    poi_geojson_path: str = "./data/sample_pois.geojson"

    privacy_geohash_precision: int = 6
    recommendation_geohash_precision: int = 7
    min_group_size: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()
