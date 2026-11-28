"""Central configuration. Secrets are read from the environment / .env file (never hard-coded)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional
    load_dotenv = None

ROOT_DIR = Path(__file__).resolve().parent.parent
if load_dotenv:
    load_dotenv(ROOT_DIR / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "src"))
CACHE_DIR = Path(os.getenv("CACHE_DIR", ROOT_DIR / ".cache"))
FRONTEND_DIR = ROOT_DIR / "frontend"

TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
OMDB_API_KEY = os.getenv("OMDB_API_KEY", "").strip()      # optional (Rotten Tomatoes / Metacritic)
APP_PASSWORD = os.getenv("APP_PASSWORD", "").strip()   # set when the app is reachable from the internet
# on a Hugging Face Space (SPACE_ID is set by HF) the API refuses to serve profiles until APP_PASSWORD is set
REQUIRE_PASSWORD = bool(os.getenv("SPACE_ID")) or os.getenv("REQUIRE_PASSWORD", "0") == "1"
DEFAULT_REGION = os.getenv("DEFAULT_REGION", "TR").strip().upper()
ENABLE_SERIALIZD = os.getenv("ENABLE_SERIALIZD", "1") == "1"   # unofficial public-profile endpoints
DOWNLOAD_IMDB_RATINGS = os.getenv("DOWNLOAD_IMDB_RATINGS", "1") == "1"

# Personal / non-commercial project: be polite to every upstream service.
HTTP_TIMEOUT = 12.0
TMDB_MAX_CONCURRENCY = 8
CACHE_TTL_SECONDS = 7 * 24 * 3600
USER_AGENT = "CineMood/1.0 (personal, non-commercial recommender course project)"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
