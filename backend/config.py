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
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip().lower()   # gemini | ollama | openai | groq | "" (auto)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest").strip() or "gemini-flash-lite-latest"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").strip().rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"
APP_PASSWORD = os.getenv("APP_PASSWORD", "").strip()   # set when the app is reachable from the internet
# on a Hugging Face Space (SPACE_ID is set by HF) the API refuses to serve profiles until APP_PASSWORD is set
REQUIRE_PASSWORD = bool(os.getenv("SPACE_ID")) or os.getenv("REQUIRE_PASSWORD", "0") == "1"
DEFAULT_REGION = os.getenv("DEFAULT_REGION", "TR").strip().upper()
DOWNLOAD_IMDB_RATINGS = os.getenv("DOWNLOAD_IMDB_RATINGS", "1") == "1"

# Personal / non-commercial project: be polite to every upstream service.
HTTP_TIMEOUT = 12.0
TMDB_MAX_CONCURRENCY = 8
CACHE_TTL_SECONDS = 7 * 24 * 3600
USER_AGENT = "CineMood/1.0 (personal, non-commercial recommender course project)"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
