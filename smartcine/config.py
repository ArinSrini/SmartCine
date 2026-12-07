"""Central configuration. Secrets come from environment variables / a local .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


class Config:
    # TMDB: either a v4 "API Read Access Token" (preferred) or a v3 API key.
    TMDB_READ_TOKEN = os.getenv("TMDB_READ_TOKEN", "").strip()
    TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
    TMDB_REGION = os.getenv("TMDB_REGION", "IN")          # watch providers / release region
    TMDB_LANGUAGE = os.getenv("TMDB_LANGUAGE", "en-US")

    # Local backend storage (SQLite). Holds the API cache, the growing movie
    # catalogue, user feedback and bandit state. Never committed to git.
    # If a writable /data volume is mounted (e.g. a persistent disk), use it so the cache survives restarts.
    _default_data = Path("/data/smartcine") if os.access("/data", os.W_OK) else ROOT / "instance"
    DATA_DIR = Path(os.getenv("SMARTCINE_DATA_DIR", _default_data))
    DB_PATH = DATA_DIR / "smartcine.db"

    # Pre-trained, compact model artefacts that ARE committed (< 10 MB total).
    MODEL_DIR = ROOT / "models"

    # Sentence-embedding model (downloaded once into the user cache, not the repo).
    EMBED_MODEL = os.getenv("SMARTCINE_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    EMBED_CACHE = Path(os.getenv("SMARTCINE_EMBED_CACHE", Path.home() / ".cache" / "smartcine"))

    # Cache TTLs (seconds)
    TTL_LISTS = 6 * 3600          # trending / now playing / upcoming
    TTL_DETAILS = 7 * 24 * 3600   # a movie's details, credits, keywords
    TTL_SEARCH = 24 * 3600

    SECRET_KEY = os.getenv("SECRET_KEY", "dev-smartcine")
    # Shared secret for POST /api/admin/refresh (used by the monthly GitHub Action). Empty = disabled.
    REFRESH_TOKEN = os.getenv("REFRESH_TOKEN", "").strip()
